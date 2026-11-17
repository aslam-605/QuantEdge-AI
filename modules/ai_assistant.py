"""Local AI assistant backed by Ollama.

Uses Python requests against http://localhost:11434/api/chat.
The assistant never fabricates market facts and always returns structured
fallbacks when the local LLM is missing, overloaded, or returns invalid data.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Iterator, List, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:11434/api/chat"
DEFAULT_TIMEOUT = 90.0
DEFAULT_MODEL = "qwen3:0.6b"
FALLBACK_MODELS = ("qwen3:4b", "qwen3:0.6b")
LEGACY_DEFAULT_MODELS = {"qwen3.5:4b", "qwen3:4b"}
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


class OllamaAssistant:
    """Thin wrapper around the Ollama chat API."""

    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = base_url
        self.requested_model = model.strip() or DEFAULT_MODEL
        self.model = self.requested_model
        self.fallback_used = False
        self.timeout = timeout
        self.connected = False
        self.available = False
        self._last_probe_at = 0.0
        self._probe()

    def _probe(self) -> None:
        try:
            self.model = self.requested_model
            self.fallback_used = False
            self.connected = False
            self.available = False
            resp = requests.get(self.base_url.replace("/api/chat", "/api/tags"), timeout=3.0)
            self.connected = resp.ok
            if self.connected:
                try:
                    payload = resp.json()
                    model_rows = payload.get("models", []) if isinstance(payload, dict) else []
                    model_names = {
                        item["name"]
                        for item in model_rows
                        if isinstance(item, dict) and isinstance(item.get("name"), str)
                    }
                    model_sizes = {
                        item["name"]: item["size"]
                        for item in model_rows
                        if isinstance(item, dict)
                        and isinstance(item.get("name"), str)
                        and isinstance(item.get("size"), (int, float))
                    }
                    candidates = [self.requested_model] if self.requested_model in model_names else []
                    if self.requested_model in LEGACY_DEFAULT_MODELS | {DEFAULT_MODEL}:
                        candidates.extend(
                            candidate
                            for candidate in FALLBACK_MODELS
                            if candidate in model_names and candidate not in candidates
                        )
                        candidates.extend(
                            sorted(
                                model_names.difference(candidates),
                                key=lambda name: (model_sizes.get(name, float("inf")), name),
                            )
                        )
                    for candidate in candidates:
                        if self._model_is_available(candidate):
                            self.model = candidate
                            self.available = True
                            break
                    self.fallback_used = self.available and self.model != self.requested_model
                except (ValueError, TypeError) as exc:
                    logger.warning("Ollama returned invalid model metadata: %s", exc)
                    self.available = False
        except Exception as exc:
            logger.warning("Ollama probe failed: %s", exc)
            self.connected = False
            self.available = False
        finally:
            self._last_probe_at = time.monotonic()

    def _model_is_available(self, model_name: str) -> bool:
        try:
            response = requests.post(
                self.base_url.replace("/api/chat", "/api/show"),
                json={"model": model_name},
                timeout=3.0,
            )
            return response.ok
        except requests.RequestException as exc:
            logger.warning("Ollama model check failed for %s: %s", model_name, exc)
            return False

    def chat(
        self,
        message: str,
        context: str = "market_summary",
        structured_data: Optional[Dict[str, Any]] = None,
        max_tokens: int = 320,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        if not self.available:
            return self._failure("ollama_unavailable", "Ollama is not available or the configured model was not found.")

        data = self._build_payload(message, context, structured_data, max_tokens, conversation_history)
        try:
            resp = requests.post(
                self.base_url,
                json=data,
                timeout=self.timeout,
            )
            if not resp.ok:
                return self._failure("ollama_api_error", resp.text)
            payload = resp.json()
            if isinstance(payload, dict):
                msg = payload.get("message", {}) if isinstance(payload.get("message", {}), dict) else {}
                text = msg.get("content", "")
            else:
                text = str(payload)
            return self._parse_text(text, message, context, structured_data)
        except Exception as exc:
            logger.warning("Ollama request failed: %s", exc)
            return self._failure("ollama_api_error", str(exc))

    def stream_chat(
        self,
        message: str,
        context: str = "market_summary",
        structured_data: Optional[Dict[str, Any]] = None,
        max_tokens: int = 320,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[str]:
        if not self.available:
            raise RuntimeError("Ollama is not available or the configured model was not found.")

        payload = self._build_payload(
            message,
            context,
            structured_data,
            max_tokens,
            conversation_history,
        )
        payload["stream"] = True
        try:
            with requests.post(
                self.base_url,
                json=payload,
                timeout=(3.0, self.timeout),
                stream=True,
            ) as response:
                if not response.ok:
                    detail = response.text.strip() or f"HTTP {response.status_code}"
                    raise RuntimeError(f"Ollama request failed: {detail}")

                received_text = False
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError("Ollama returned an invalid streaming response.") from exc

                    if chunk.get("error"):
                        raise RuntimeError(f"Ollama error: {chunk['error']}")
                    message_chunk = chunk.get("message", {})
                    text = message_chunk.get("content", "") if isinstance(message_chunk, dict) else ""
                    if text:
                        received_text = True
                        yield text

                if not received_text:
                    raise RuntimeError("Ollama returned no final answer.")
        except requests.RequestException as exc:
            logger.warning("Ollama streaming request failed: %s", exc)
            raise RuntimeError(f"Could not reach the local Ollama service: {exc}") from exc

    def status(self, refresh: bool = False) -> Dict[str, Any]:
        if refresh or time.monotonic() - self._last_probe_at >= STATUS_REFRESH_INTERVAL:
            self._probe()
        return {
            "connected": self.connected,
            "available": self.available,
            "model": self.model,
            "requested_model": self.requested_model,
            "fallback_used": self.fallback_used,
            "api_url": self.base_url,
            "installed": self.connected,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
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
            payload_for_llm = json.dumps(structured_data, ensure_ascii=False, indent=2)
            content += payload_for_llm
        else:
            content += "No structured data supplied."

        content += f"\n\nUser: {message}"
        messages.append({"role": "user", "content": content})
        return {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.25, "num_ctx": 1024, "num_predict": max_tokens},
            "keep_alive": 300,
        }

    def _parse_text(self, text: str, user_message: str, context: str, structured_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        clean = " ".join((text or "").split())
        if not clean:
            return self._failure("empty_response", "Ollama returned no final answer.")
        try:
            json.loads(clean)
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
