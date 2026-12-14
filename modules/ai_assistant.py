"""Local AI assistant backed by LM Studio's OpenAI-compatible API."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Iterator, List, Optional

from openai import APITimeoutError, OpenAI, OpenAIError
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:1235/v1"
DEFAULT_TIMEOUT = 90.0
DEFAULT_MODEL = "qwen2.5-1.5b-instruct"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
STATUS_REFRESH_INTERVAL = 15.0

SYSTEM_PROMPT = (
    "You are QuantEdge AI's financial market analysis assistant.\n"
    "Rules:\n"
    "- You only use the market data supplied by the caller for factual claims.\n"
    "- Never fabricate prices, open interest, implied volatility, expiry dates, or live data.\n"
    "- State clearly when data is missing, stale, or a source is unavailable.\n"
    "- Distinguish observed facts from predictions.\n"
    "- Explain uncertainty and limitations.\n"
    "- Do not guarantee profits or present predictions as personalised financial advice.\n"
    "- Never execute trades."
)

DEFAULT_CONTEXTS = {
    "market_trends": "Summarise what the supplied price and indicator data shows about the trend, momentum, and volatility. Separate observed data from any prediction.",
    "technical_indicators": "Explain RSI, MACD, EMA, SMA, VWAP, Bollinger Bands, ATR, and stochastic RSI using the supplied values. Give only definitions and rule-based interpretations.",
    "ml_predictions": "Explain the supplied machine-learning probabilities and predicted class. Do not claim historical accuracy guarantees future performance.",
    "options_chain": "Summarise the supplied options data. Explain call/put, strike, expiry, open interest, volume, PCR, volatility, and Greeks from the actual numbers given. Say if the data is UNAVAILABLE.",
    "options_greeks": "Explain delta, gamma, theta, and vega using the supplied values. Do not invent numbers.",
    "order_blocks_fvg": "Explain order blocks, fair value gaps, break of structure, and change of character as rule-based technical interpretations. Clearly state they are not verified institutional flow.",
    "trading_signals": "Explain the supplied signal, suggested entry, stop-loss, targets, RR, and ML probabilities. Do not claim guaranteed results.",
    "market_summary": "Write a short, neutral market summary from the supplied market data. State whether data is LIVE, DELAYED, HISTORICAL, SIMULATED, or UNAVAILABLE.",
    "stock_performance": "Summarise supplied stock performance using the actual price, change, volume, and indicator data. Do not add unsupported facts.",
}


def _read_streamlit_secret(name: str) -> Optional[str]:
    try:
        value = st.secrets.get(name)
    except Exception:
        return None
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _configured_value(name: str, default: Optional[str] = None) -> Optional[str]:
    secret_value = _read_streamlit_secret(name)
    if secret_value is not None:
        return secret_value
    environment_value = os.getenv(name)
    if environment_value is not None and environment_value.strip():
        return environment_value.strip()
    return default


def get_ai_provider_config() -> Dict[str, Optional[str]]:
    provider = (_configured_value("AI_PROVIDER", "lm_studio") or "lm_studio").strip().lower()
    if provider in {"google", "google_gemini", "gemini"}:
        provider = "gemini"
    elif provider not in {"lm_studio", "gemini"}:
        provider = "lm_studio"

    return {
        "provider": provider,
        "lm_studio_base_url": _configured_value("LM_STUDIO_BASE_URL", DEFAULT_URL),
        "lm_studio_model": _configured_value("LM_STUDIO_MODEL", DEFAULT_MODEL),
        "gemini_api_key": _configured_value("GEMINI_API_KEY"),
        "gemini_model": _configured_value("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    }


def create_ai_assistant(
    provider: Optional[str] = None,
    lm_base_url: Optional[str] = None,
    lm_model: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    gemini_model: Optional[str] = None,
) -> Any:
    config = get_ai_provider_config()
    selected_provider = (provider or config["provider"]).strip().lower()
    if selected_provider in {"google", "google_gemini", "gemini"}:
        selected_provider = "gemini"
    elif selected_provider != "lm_studio":
        selected_provider = "lm_studio"

    if selected_provider == "gemini":
        return GeminiAssistant(
            api_key=gemini_api_key if gemini_api_key is not None else config["gemini_api_key"],
            model=gemini_model or config["gemini_model"] or DEFAULT_GEMINI_MODEL,
        )

    return LMStudioAssistant(
        base_url=lm_base_url or config["lm_studio_base_url"] or DEFAULT_URL,
        model=lm_model or config["lm_studio_model"] or DEFAULT_MODEL,
    )


class LMStudioAssistant:
    """Client for LM Studio's local OpenAI-compatible chat API."""

    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.requested_model = (model or "").strip()
        self.model = self.requested_model
        self.timeout = timeout
        self.client = OpenAI(
            base_url=self.base_url,
            # The SDK requires a value; LM Studio does not need a real API key.
            api_key="lm-studio",
            timeout=self.timeout,
            max_retries=0,
        )
        self.connected = False
        self.available = False
        self.model_found = False
        self.chat_model = False
        self.model_loaded: Optional[bool] = None
        self.models: List[str] = []
        self.loaded_models: List[str] = []
        self.chat_models: List[str] = []
        self.load_state_known = False
        self._last_probe_at = 0.0
        self._probe()

    def _probe(self) -> None:
        self.connected = False
        self.available = False
        self.model_found = False
        self.chat_model = False
        self.model_loaded = None
        self.models = []
        self.loaded_models = []
        self.chat_models = []
        self.load_state_known = False
        self.model = self.requested_model

        try:
            api_models = [
                item.id
                for item in self.client.models.list(timeout=3.0).data
                if isinstance(getattr(item, "id", None), str)
            ]
            self.connected = True

            native_url = self._native_models_url()
            try:
                native_response = requests.get(native_url, timeout=3.0)
                if native_response.ok:
                    native_payload = native_response.json()
                    native_rows = native_payload.get("models", []) if isinstance(native_payload, dict) else []
                    if not isinstance(native_rows, list):
                        raise TypeError("LM Studio loaded-model listing was not an array.")
                    available_models: List[str] = []
                    loaded_models = set()
                    chat_models = set()
                    for item in native_rows:
                        if not isinstance(item, dict):
                            continue
                        key = item.get("key")
                        if isinstance(key, str):
                            available_models.append(key)
                            if item.get("type") == "llm":
                                chat_models.add(key)
                            instances = item.get("loaded_instances", [])
                            if isinstance(instances, list) and instances:
                                loaded_models.add(key)
                                for instance in instances:
                                    if isinstance(instance, dict) and isinstance(instance.get("id"), str):
                                        loaded_models.add(instance["id"])
                                        if item.get("type") == "llm":
                                            chat_models.add(instance["id"])
                    self.models = list(dict.fromkeys(available_models + api_models))
                    self.loaded_models = sorted(loaded_models)
                    self.chat_models = sorted(chat_models)
                    self.load_state_known = True
                else:
                    logger.warning("LM Studio loaded-model check failed: HTTP %s", native_response.status_code)
                    self.models = list(dict.fromkeys(api_models))
                    self.chat_models = list(api_models)
            except requests.RequestException as exc:
                logger.warning("LM Studio loaded-model check failed: %s", exc)
                self.models = list(dict.fromkeys(api_models))
                self.chat_models = list(api_models)
            except (ValueError, TypeError) as exc:
                logger.warning("LM Studio returned invalid loaded-model metadata: %s", exc)
                self.models = list(dict.fromkeys(api_models))
                self.chat_models = list(api_models)

            if not self.model:
                selected_model = next(
                    (
                        model
                        for model in api_models
                        if model in self.chat_models and model in self.loaded_models
                    ),
                    None,
                )
                if selected_model is None:
                    selected_model = next((model for model in api_models if model in self.chat_models), None)
                self.model = selected_model or (api_models[0] if api_models else (self.models[0] if self.models else ""))
            if self.model:
                self.model_found = self.model in self.models or self.model in self.loaded_models
                self.chat_model = self.model in self.chat_models
                self.model_loaded = self.model in self.loaded_models if self.load_state_known else None
                self.available = (
                    self.model_found
                    and self.chat_model
                    and self.model in api_models
                    and self.model_loaded is not False
                )
        except OpenAIError as exc:
            self.connected = getattr(exc, "status_code", None) is not None
            logger.warning("LM Studio model listing failed: %s", exc)
        except requests.RequestException as exc:
            logger.warning("LM Studio probe failed: %s", exc)
        except (ValueError, TypeError) as exc:
            logger.warning("LM Studio returned invalid model metadata: %s", exc)
        finally:
            self._last_probe_at = time.monotonic()

    def _native_models_url(self) -> str:
        server_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        return f"{server_url}/api/v1/models"

    def chat(
        self,
        message: str,
        context: str = "market_summary",
        structured_data: Optional[Dict[str, Any]] = None,
        max_tokens: int = 320,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        self.status()
        if not self.available:
            return self._failure("lm_studio_unavailable", self._unavailable_detail())

        payload = self._build_payload(message, context, structured_data, max_tokens, conversation_history)
        try:
            response = self.client.chat.completions.create(
                **payload,
            )
            choices = response.choices
            choice = choices[0] if choices else None
            text = choice.message.content if choice and choice.message else ""
            return self._parse_text(text, message, context, structured_data)
        except OpenAIError as exc:
            logger.warning("LM Studio chat request failed: %s", exc)
            error_code = "lm_studio_timeout" if isinstance(exc, APITimeoutError) else "lm_studio_api_error"
            return self._failure(error_code, str(exc))

    def stream_chat(
        self,
        message: str,
        context: str = "market_summary",
        structured_data: Optional[Dict[str, Any]] = None,
        max_tokens: int = 320,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        self.status()
        if not self.available:
            raise RuntimeError(self._unavailable_detail())

        payload = self._build_payload(
            message,
            context,
            structured_data,
            max_tokens,
            conversation_history,
        )
        payload["stream"] = True
        try:
            with self.client.chat.completions.create(**payload) as response:
                received_text = False
                for chunk in response:
                    choice = chunk.choices[0] if chunk.choices else None
                    text = choice.delta.content if choice and choice.delta else ""
                    if text:
                        received_text = True
                        yield text

                if not received_text:
                    raise RuntimeError("LM Studio returned no final answer.")
        except OpenAIError as exc:
            logger.warning("LM Studio streaming request failed: %s", exc)
            error_code = "timed out" if isinstance(exc, APITimeoutError) else "failed"
            raise RuntimeError(f"LM Studio request {error_code}: {exc}") from exc

    def status(self, refresh: bool = False) -> Dict[str, Any]:
        if refresh or time.monotonic() - self._last_probe_at >= STATUS_REFRESH_INTERVAL:
            self._probe()
        return {
            "connected": self.connected,
            "available": self.available,
            "model": self.model,
            "requested_model": self.requested_model,
            "models": list(self.models),
            "loaded_models": list(self.loaded_models),
            "chat_models": list(self.chat_models),
            "model_found": self.model_found,
            "chat_model": self.chat_model,
            "model_loaded": self.model_loaded,
            "load_state_known": self.load_state_known,
            "api_url": self.base_url,
            "installed": self.connected,
        }

    def _unavailable_detail(self) -> str:
        if not self.connected:
            return "Cannot connect to LM Studio. Start its local server and retry."
        if self.model and not self.model_found:
            return f"Model '{self.model}' is not available in LM Studio."
        if self.model and not self.chat_model:
            return f"Model '{self.model}' is not a chat model."
        if self.model and self.model_loaded is False:
            return f"Model '{self.model}' is not loaded in LM Studio. Load it and retry."
        return "LM Studio is connected, but no chat model is currently available."

    def _build_payload(
        self,
        message: str,
        context: str,
        structured_data: Optional[Dict[str, Any]],
        max_tokens: int,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        context_text = DEFAULT_CONTEXTS.get(context, "Answer the question using the supplied data only.")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if conversation_history:
            messages.extend(
                {"role": item["role"], "content": item["content"]}
                for item in conversation_history[-6:]
                if item.get("role") in {"user", "assistant"} and item.get("content")
            )
        content = (
            "Context:\n"
            f"{context_text}\n\n"
            "Data:\n"
        )
        if structured_data:
            content += json.dumps(structured_data, ensure_ascii=False, indent=2)
        else:
            content += "No structured data supplied."
        content += f"\n\nUser: {message}"
        messages.append({"role": "user", "content": content})
        return {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": 0.25,
            "max_tokens": max_tokens,
        }

    def _parse_text(
        self,
        text: str,
        user_message: str,
        context: str,
        structured_data: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        clean = " ".join((text or "").split())
        if not clean:
            return self._failure("empty_response", "LM Studio returned no final answer.")
        try:
            parsed = json.loads(clean)
            if isinstance(parsed, dict):
                return {
                    "available": True,
                    "success": True,
                    "text": text,
                    "assistant_reply": parsed.get("answer") or clean,
                    "structured": parsed,
                    "context": context,
                }
        except json.JSONDecodeError:
            pass

        return {
            "available": True,
            "success": True,
            "text": clean,
            "assistant_reply": clean,
            "structured": None,
            "context": context,
        }

    def _failure(self, code: str, detail: str) -> Dict[str, Any]:
        return {
            "available": False,
            "success": False,
            "error_code": code,
            "message": detail,
            "assistant_reply": "I could not reach the local assistant right now.",
            "structured": None,
            "context": "default",
        }


class GeminiAssistant:
    """Client for Google's Gemini API through its OpenAI-compatible endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GEMINI_MODEL,
        base_url: str = GEMINI_URL,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.requested_model = (model or "").strip() or DEFAULT_GEMINI_MODEL
        self.model = self.requested_model
        self.timeout = timeout
        self.api_key = (api_key or "").strip()
        self.client: Optional[OpenAI] = None
        self.connected = False
        self.available = False
        self.error_code: Optional[str] = None
        self.error_detail: Optional[str] = None
        self._last_probe_at = 0.0
        if self.api_key:
            self.client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=0,
            )
        self._probe()

    def _probe(self) -> None:
        self.connected = False
        self.available = False
        self.error_code = None
        self.error_detail = None

        if not self.api_key:
            self.error_code = "gemini_missing_api_key"
            self.error_detail = "Gemini API key is missing. Configure GEMINI_API_KEY in Streamlit secrets or environment variables."
        elif self.client is None:
            self.error_code = "gemini_unavailable"
            self.error_detail = "Gemini client is unavailable."
        else:
            try:
                self.client.models.list(timeout=3.0)
                self.connected = True
                self.available = True
            except OpenAIError as exc:
                self.error_code, self.error_detail = self._classify_error(exc)
                logger.warning("Gemini model probe failed: %s", self.error_detail)
            except (ValueError, TypeError) as exc:
                self.error_code = "gemini_api_error"
                self.error_detail = f"Gemini returned invalid configuration or response data: {exc}"

        self._last_probe_at = time.monotonic()

    def _safe_error_detail(self, exc: Exception) -> str:
        detail = str(exc)
        if self.api_key:
            detail = detail.replace(self.api_key, "[REDACTED]")
        return " ".join(detail.split())

    def _classify_error(self, exc: Exception) -> tuple[str, str]:
        if isinstance(exc, APITimeoutError):
            return "gemini_timeout", "The Gemini API timed out. Retry the request."

        status_code = getattr(exc, "status_code", None)
        if status_code in {401, 403}:
            return "gemini_auth_error", "The Gemini API key is invalid or unauthorized."
        if status_code == 429:
            return "gemini_rate_limit", "Gemini API rate limit exceeded. Wait briefly and retry."
        if status_code == 408:
            return "gemini_timeout", "The Gemini API timed out. Retry the request."

        detail = self._safe_error_detail(exc)
        return "gemini_api_error", f"Gemini API request failed: {detail}"

    def chat(
        self,
        message: str,
        context: str = "market_summary",
        structured_data: Optional[Dict[str, Any]] = None,
        max_tokens: int = 320,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        self.status()
        if not self.available:
            return self._failure(
                self.error_code or "gemini_unavailable",
                self.error_detail or "Gemini is unavailable.",
                context,
            )

        payload = self._build_payload(message, context, structured_data, max_tokens, conversation_history)
        try:
            response = self.client.chat.completions.create(**payload)
            choices = response.choices
            choice = choices[0] if choices else None
            text = choice.message.content if choice and choice.message else ""
            return self._parse_text(text, context)
        except OpenAIError as exc:
            error_code, detail = self._classify_error(exc)
            logger.warning("Gemini chat request failed: %s", detail)
            return self._failure(error_code, detail, context)

    def stream_chat(
        self,
        message: str,
        context: str = "market_summary",
        structured_data: Optional[Dict[str, Any]] = None,
        max_tokens: int = 320,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        self.status()
        if not self.available:
            raise RuntimeError(self.error_detail or "Gemini is unavailable.")

        payload = self._build_payload(message, context, structured_data, max_tokens, conversation_history)
        payload["stream"] = True
        try:
            with self.client.chat.completions.create(**payload) as response:
                received_text = False
                for chunk in response:
                    choice = chunk.choices[0] if chunk.choices else None
                    text = choice.delta.content if choice and choice.delta else ""
                    if text:
                        received_text = True
                        yield text
                if not received_text:
                    raise RuntimeError("Gemini returned no final answer.")
        except OpenAIError as exc:
            error_code, detail = self._classify_error(exc)
            logger.warning("Gemini streaming request failed: %s", detail)
            raise RuntimeError(detail) from exc

    def status(self, refresh: bool = False) -> Dict[str, Any]:
        if refresh or time.monotonic() - self._last_probe_at >= STATUS_REFRESH_INTERVAL:
            self._probe()
        return {
            "connected": self.connected,
            "available": self.available,
            "model": self.model,
            "requested_model": self.requested_model,
            "models": [self.model] if self.available else [],
            "loaded_models": [self.model] if self.available else [],
            "chat_models": [self.model] if self.available else [],
            "model_found": self.available,
            "chat_model": self.available,
            "model_loaded": True if self.available else None,
            "load_state_known": True,
            "api_url": self.base_url,
            "installed": bool(self.api_key),
            "provider": "gemini",
            "error_code": self.error_code,
        }

    def _build_payload(
        self,
        message: str,
        context: str,
        structured_data: Optional[Dict[str, Any]],
        max_tokens: int,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        context_text = DEFAULT_CONTEXTS.get(context, "Answer the question using the supplied data only.")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if conversation_history:
            messages.extend(
                {"role": item["role"], "content": item["content"]}
                for item in conversation_history[-6:]
                if item.get("role") in {"user", "assistant"} and item.get("content")
            )
        content = "Context:\n" f"{context_text}\n\n" "Data:\n"
        if structured_data:
            content += json.dumps(structured_data, ensure_ascii=False, indent=2)
        else:
            content += "No structured data supplied."
        content += f"\n\nUser: {message}"
        messages.append({"role": "user", "content": content})
        return {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": 0.25,
            "max_tokens": max_tokens,
        }

    def _parse_text(self, text: str, context: str) -> Dict[str, Any]:
        clean = " ".join((text or "").split())
        if not clean:
            return self._failure("empty_response", "Gemini returned no final answer.", context)
        try:
            parsed = json.loads(clean)
            if isinstance(parsed, dict):
                return {
                    "available": True,
                    "success": True,
                    "text": text,
                    "assistant_reply": parsed.get("answer") or clean,
                    "structured": parsed,
                    "context": context,
                }
        except json.JSONDecodeError:
            pass
        return {
            "available": True,
            "success": True,
            "text": clean,
            "assistant_reply": clean,
            "structured": None,
            "context": context,
        }

    def _failure(self, code: str, detail: str, context: str) -> Dict[str, Any]:
        return {
            "available": False,
            "success": False,
            "error_code": code,
            "message": detail,
            "assistant_reply": "I could not reach Gemini right now.",
            "structured": None,
            "context": context,
        }
