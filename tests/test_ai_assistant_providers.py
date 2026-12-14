"""Mocked provider tests for the dual LM Studio and Gemini AI integration."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APITimeoutError, OpenAIError

from modules.ai_assistant import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_URL,
    GeminiAssistant,
    create_ai_assistant,
    get_ai_provider_config,
)


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks

    def __enter__(self):
        return iter(self.chunks)

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class TestGeminiAssistant(unittest.TestCase):
    def test_missing_api_key_is_unavailable_without_creating_client(self):
        with patch("modules.ai_assistant.OpenAI") as openai_client:
            assistant = GeminiAssistant(api_key="", model="gemini-test")

        openai_client.assert_not_called()
        status = assistant.status()
        self.assertFalse(status["connected"])
        self.assertFalse(status["available"])
        self.assertEqual(status["error_code"], "gemini_missing_api_key")
        self.assertEqual(assistant.chat("Hello")["error_code"], "gemini_missing_api_key")

    def test_gemini_chat_uses_openai_compatible_endpoint_and_history(self):
        client = Mock()
        client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id="gemini-test")])
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"Bullish from supplied data"}'))]
        )

        with patch("modules.ai_assistant.OpenAI", return_value=client) as openai_client:
            assistant = GeminiAssistant(api_key="secret-value", model="gemini-test")
            result = assistant.chat(
                "Explain",
                context="trading_signals",
                structured_data={"price": 100},
                conversation_history=[
                    {"role": "user", "content": "Earlier question"},
                    {"role": "assistant", "content": "Earlier answer"},
                ],
                max_tokens=42,
            )

        openai_client.assert_called_once_with(
            base_url=GEMINI_URL.rstrip("/"),
            api_key="secret-value",
            timeout=90.0,
            max_retries=0,
        )
        payload = client.chat.completions.create.call_args.kwargs
        self.assertEqual(payload["model"], "gemini-test")
        self.assertEqual(payload["max_tokens"], 42)
        self.assertEqual(payload["messages"][1]["content"], "Earlier question")
        self.assertEqual(payload["messages"][2]["content"], "Earlier answer")
        self.assertIn("100", payload["messages"][-1]["content"])
        self.assertTrue(result["success"])
        self.assertEqual(result["assistant_reply"], "Bullish from supplied data")

    def test_gemini_streaming(self):
        client = Mock()
        client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id="gemini-test")])
        client.chat.completions.create.return_value = FakeStream(
            [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Gemini"))]),
            ]
        )

        with patch("modules.ai_assistant.OpenAI", return_value=client):
            assistant = GeminiAssistant(api_key="secret-value", model="gemini-test")
            streamed = "".join(
                assistant.stream_chat(
                    "Reply",
                    structured_data={"status": "HISTORICAL"},
                    conversation_history=[{"role": "user", "content": "Earlier"}],
                )
            )

        payload = client.chat.completions.create.call_args.kwargs
        self.assertTrue(payload["stream"])
        self.assertEqual(streamed, "Hello Gemini")

    def test_gemini_authentication_error_is_reported_without_key(self):
        client = Mock()
        error = OpenAIError("invalid API credential")
        error.status_code = 401
        client.models.list.side_effect = error

        with patch("modules.ai_assistant.OpenAI", return_value=client):
            assistant = GeminiAssistant(api_key="secret-value")

        status = assistant.status()
        self.assertFalse(status["available"])
        self.assertEqual(status["error_code"], "gemini_auth_error")
        self.assertNotIn("secret-value", status.get("message", ""))

    def test_gemini_rate_limit_timeout_and_api_errors_are_classified(self):
        cases = [
            (429, "gemini_rate_limit"),
            (408, "gemini_timeout"),
            (500, "gemini_api_error"),
        ]
        for status_code, expected_code in cases:
            with self.subTest(status_code=status_code):
                client = Mock()
                client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id="gemini-test")])
                error = OpenAIError(f"provider status {status_code}")
                error.status_code = status_code
                client.chat.completions.create.side_effect = error

                with patch("modules.ai_assistant.OpenAI", return_value=client):
                    assistant = GeminiAssistant(api_key="secret-value", model="gemini-test")
                    result = assistant.chat("Explain")

                self.assertFalse(result["success"])
                self.assertEqual(result["error_code"], expected_code)

    def test_gemini_timeout_exception_is_classified(self):
        client = Mock()
        client.models.list.return_value = SimpleNamespace(data=[SimpleNamespace(id="gemini-test")])
        client.chat.completions.create.side_effect = APITimeoutError(
            request=httpx.Request("POST", "https://generativelanguage.googleapis.com")
        )

        with patch("modules.ai_assistant.OpenAI", return_value=client):
            assistant = GeminiAssistant(api_key="secret-value")
            result = assistant.chat("Explain")

        self.assertFalse(result["success"])
        self.assertEqual(result["error_code"], "gemini_timeout")


class TestProviderSelection(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("AI_PROVIDER", None)
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GEMINI_MODEL", None)
        os.environ.pop("LM_STUDIO_BASE_URL", None)
        os.environ.pop("LM_STUDIO_MODEL", None)

    def test_streamlit_secret_takes_precedence_over_environment(self):
        os.environ["AI_PROVIDER"] = "lm_studio"
        with patch(
            "modules.ai_assistant._read_streamlit_secret",
            side_effect=lambda name: "gemini" if name == "AI_PROVIDER" else None,
        ):
            config = get_ai_provider_config()
        self.assertEqual(config["provider"], "gemini")

    def test_environment_provider_and_gemini_settings(self):
        os.environ["AI_PROVIDER"] = "gemini"
        os.environ["GEMINI_API_KEY"] = "env-key"
        os.environ["GEMINI_MODEL"] = "gemini-env-model"
        with patch("modules.ai_assistant._read_streamlit_secret", return_value=None):
            config = get_ai_provider_config()
        self.assertEqual(config["provider"], "gemini")
        self.assertEqual(config["gemini_api_key"], "env-key")
        self.assertEqual(config["gemini_model"], "gemini-env-model")

    def test_default_provider_is_lm_studio_and_gemini_model_has_default(self):
        with patch("modules.ai_assistant._read_streamlit_secret", return_value=None):
            with patch.dict(os.environ, {}, clear=True):
                config = get_ai_provider_config()
        self.assertEqual(config["provider"], "lm_studio")
        self.assertEqual(config["gemini_model"], DEFAULT_GEMINI_MODEL)

    def test_factory_creates_gemini_assistant(self):
        with patch("modules.ai_assistant._read_streamlit_secret", return_value=None):
            with patch("modules.ai_assistant.GeminiAssistant") as gemini_type:
                create_ai_assistant(provider="gemini", gemini_api_key="test-key")
        gemini_type.assert_called_once()
        self.assertIn("generativelanguage.googleapis.com", GEMINI_URL)


if __name__ == "__main__":
    unittest.main()
