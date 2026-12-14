"""Non-destructive checks for options, chart, signal, and assistant workflows."""

from __future__ import annotations

import sqlite3
import unittest
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pandas as pd
from openai import APITimeoutError, OpenAIError

from modules.ai_assistant import LMStudioAssistant
from modules.charting import interactive_candlestick_figure
from modules.database import SCHEMA
from modules.options_chain import (
    YfinanceOptionsAdapter,
    analyze_contract,
    chain_statistics,
    contract_candles,
    load_csv_options,
    load_option_candles,
    nearest_expiry,
    prepare_chain_table,
)
from modules.paper_trading import book_option_trade
from modules.signal_engine import generate_signal


def _csv_bytes(rows: list[str]) -> bytes:
    return "\n".join(rows).encode("utf-8")


def _assistant_fixture(model_ids: list[str], model_rows: list[dict]):
    client = Mock()
    client.models.list.return_value = SimpleNamespace(
        data=[SimpleNamespace(id=model_id) for model_id in model_ids]
    )
    native_response = Mock(ok=True)
    native_response.json.return_value = {"models": model_rows}
    return client, native_response


class TestOptionsDataWorkflow(unittest.TestCase):
    def setUp(self):
        self.expiry = (date.today() + timedelta(days=14)).isoformat()
        self.chain_csv = _csv_bytes(
            [
                "symbol,expiry,strike,option_type,ltp,change,open_interest,change_in_open_interest,volume,iv,delta,gamma,theta,vega,timestamp",
                f"NIFTY 50,{self.expiry},24900,CE,160,4,500,40,120,18,0.7,0.01,-0.2,0.1,2026-10-31T12:00:00Z",
                f"NIFTY 50,{self.expiry},24900,PE,80,-3,300,-20,90,19,-0.3,0.01,-0.2,0.1,2026-10-31T12:00:00Z",
                f"NIFTY 50,{self.expiry},25000,CE,110,5,1200,60,400,17,0.5,0.02,-0.3,0.2,2026-10-31T12:00:00Z",
                f"NIFTY 50,{self.expiry},25000,PE,130,-4,900,30,350,18,-0.5,0.02,-0.3,0.2,2026-10-31T12:00:00Z",
                f"NIFTY 50,{self.expiry},25100,CE,60,2,200,10,70,20,0.2,0.01,-0.1,0.1,2026-10-31T12:00:00Z",
                f"NIFTY 50,{self.expiry},25100,PE,180,6,1500,80,500,21,-0.7,0.01,-0.4,0.2,2026-10-31T12:00:00Z",
            ]
        )

    def test_expiry_selection_uses_nearest_upcoming(self):
        today = datetime.now(timezone.utc).date()
        past = (today - timedelta(days=1)).isoformat()
        soon = (today + timedelta(days=2)).isoformat()
        later = (today + timedelta(days=8)).isoformat()
        self.assertEqual(nearest_expiry([later, past, soon]), soon)
        self.assertIsNone(nearest_expiry([past]))
        self.assertEqual(nearest_expiry([past], allow_past=True), past)

    def test_chain_atm_moneyness_pcr_and_max_pain(self):
        loaded = load_csv_options(self.chain_csv)
        self.assertTrue(loaded["available"], loaded)
        table = prepare_chain_table(loaded["data"], "NIFTY 50", self.expiry, 25020.0, strike_range=1)
        self.assertEqual(table["Strike"].tolist(), [24900.0, 25000.0, 25100.0])
        atm = table.loc[table["ATM"]].iloc[0]
        self.assertEqual(atm["CE Status"], "ATM")
        self.assertEqual(atm["PE Status"], "ATM")
        self.assertEqual(table.iloc[0]["CE Status"], "ITM")
        self.assertEqual(table.iloc[-1]["PE Status"], "ITM")
        unknown = prepare_chain_table(loaded["data"], "NIFTY 50", self.expiry, None, strike_range=1)
        self.assertFalse(unknown["ATM"].any())
        self.assertEqual(set(unknown["CE Status"]), {"Unknown"})
        stats = chain_statistics(loaded["data"], "NIFTY 50", self.expiry)
        self.assertGreater(stats["pcr"], 0)
        self.assertIn(stats["max_pain"], (24900.0, 25000.0, 25100.0))
        self.assertEqual(stats["max_ce_oi"]["strike"], 25000.0)
        self.assertEqual(stats["max_pe_oi"]["strike"], 25100.0)

    def test_option_candles_are_filtered_to_exact_contract(self):
        rows = [
            "symbol,expiry,strike,option_type,timestamp,open,high,low,close,volume",
            f"NIFTY 50,{self.expiry},25000,CE,2026-10-30T10:00:00Z,100,110,95,105,1000",
            f"NIFTY 50,{self.expiry},25000,CE,2026-10-31T10:00:00Z,105,115,100,112,1300",
            f"NIFTY 50,{self.expiry},25000,PE,2026-10-31T10:00:00Z,120,125,110,115,800",
            f"NIFTY 50,{self.expiry},25100,CE,2026-10-31T10:00:00Z,70,80,65,75,400",
        ]
        loaded = load_option_candles(_csv_bytes(rows))
        self.assertTrue(loaded["available"], loaded)
        ce = contract_candles(loaded["data"], "NIFTY 50", self.expiry, 25000, "CE")
        self.assertEqual(len(ce), 2)
        self.assertEqual(float(ce["close"].iloc[-1]), 112.0)
        self.assertEqual(contract_candles(loaded["data"], "NIFTY 50", self.expiry, 25000, "PE").shape[0], 1)

    def test_option_analysis_requires_price_and_oi_for_buildup(self):
        loaded = load_csv_options(self.chain_csv)
        data = loaded["data"]
        contract = data[(data["strike"] == 25000) & (data["option_type"] == "CE")].iloc[0]
        index = pd.date_range("2026-09-01", periods=30, freq="D")
        close = pd.Series(np.linspace(80, 110, 30), index=index)
        candles = pd.DataFrame({"open": close - 1, "high": close + 2, "low": close - 2, "close": close, "volume": range(1000, 1030)}, index=index)
        analysis = analyze_contract(contract, candles, data, 25000)
        self.assertEqual(analysis["moneyness"], "ATM")
        self.assertIn("buildup", analysis["oi_analysis"].lower())
        self.assertIn(analysis["overall"], {"Bullish", "Bearish", "Neutral"})
        missing_oi = contract.copy()
        missing_oi["change_in_open_interest"] = np.nan
        self.assertEqual(analyze_contract(missing_oi, candles, data, 25000)["oi_analysis"], "Insufficient data")

    def test_no_index_provider_data_is_explicitly_unavailable(self):
        adapter = YfinanceOptionsAdapter()
        for symbol in ("NIFTY 50", "BANK NIFTY"):
            with self.subTest(symbol=symbol):
                result = adapter.get_chain(symbol)
                self.assertFalse(result["available"])
                self.assertEqual(result["status"], "UNAVAILABLE")
                self.assertIsNone(result["data"])

    def test_invalid_or_empty_csv_is_unavailable(self):
        result = load_csv_options(_csv_bytes(["symbol,expiry", "NIFTY 50,2026-11-05"]))
        self.assertFalse(result["available"])
        self.assertIn("Missing", result["error"])
        candles = load_option_candles(_csv_bytes(["symbol,expiry", "NIFTY 50,2026-11-05"]))
        self.assertFalse(candles["available"])


class TestIntegratedAnalysisHelpers(unittest.TestCase):
    def test_interactive_chart_has_separate_indicator_panels(self):
        index = pd.date_range("2026-01-01", periods=40, freq="D")
        close = pd.Series(np.linspace(100, 140, len(index)), index=index)
        frame = pd.DataFrame({"open": close - 1, "high": close + 2, "low": close - 2, "close": close, "volume": 1000}, index=index)
        figure = interactive_candlestick_figure(frame, "Fixture", ["EMA 9", "Volume", "RSI", "MACD"])
        self.assertEqual(len(figure.data), 7)
        self.assertTrue(figure.layout.xaxis.rangeselector)
        self.assertEqual(figure.data[0].type, "candlestick")
        light_figure = interactive_candlestick_figure(frame, "Fixture", ["EMA 9"], theme="Light")
        self.assertEqual(light_figure.layout.paper_bgcolor, "#F2F6F6")

    def test_signal_risk_reward_and_sourced_freshness(self):
        result = generate_signal(
            {"close": 100, "rsi": 55, "ema9": 105, "ema20": 103, "ema50": 101, "trend_direction": "BULLISH"},
            {"BULLISH": 0.8, "BEARISH": 0.1, "NEUTRAL": 0.1},
            support=[90, 95],
            resistance=[110, 115],
            state={"timestamp": "2026-10-31T12:00:00Z", "freshness": "HISTORICAL"},
        )
        self.assertEqual(result["signal"], "BUY")
        self.assertEqual(result["risk_to_reward"], 2.0)
        self.assertEqual(result["data_freshness"], "HISTORICAL")
        self.assertTrue(result["signal_timestamp"])

    def test_neutral_model_probability_does_not_create_bearish_signal_from_ema_alone(self):
        result = generate_signal(
            {"close": 100, "rsi": 55, "ema9": 95, "ema20": 98, "ema50": 101, "trend_direction": "BEARISH"},
            {"BULLISH": 0.02, "BEARISH": 0.03, "NEUTRAL": 0.95},
        )
        self.assertEqual(result["signal"], "HOLD")
        self.assertEqual(result["confidence"], 0.95)

    def test_option_paper_order_uses_in_memory_database(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        connection.executescript(SCHEMA)
        connection.execute(
            """INSERT INTO paper_accounts
               (account_key,start_balance,current_balance,invested_capital,portfolio_value,currency,created_at,updated_at)
               VALUES ('fixture',100000,100000,0,100000,'INR','now','now')"""
        )
        connection.commit()
        expiry = (datetime.now(timezone.utc).date() + timedelta(days=10)).isoformat()
        order = book_option_trade(connection, "fixture", "NIFTY 50", expiry, 25000, "CE", 2, 100, 5)
        account = connection.execute("SELECT current_balance, invested_capital FROM paper_accounts WHERE account_key='fixture'").fetchone()
        self.assertEqual(order["status"], "SUCCESS")
        self.assertEqual(account["current_balance"], 99795)
        self.assertEqual(account["invested_capital"], 205)
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM options_trade_history").fetchone()[0], 1)
        connection.close()

    def test_lm_studio_detects_loaded_model_and_sends_structured_conversation(self):
        model_id = "qwen2.5-1.5b-instruct"
        client, native_response = _assistant_fixture(
            [model_id, "text-embedding-nomic-embed-text-v1.5"],
            [
                {"type": "llm", "key": model_id, "loaded_instances": [{"id": model_id}]},
                {"type": "embedding", "key": "text-embedding-nomic-embed-text-v1.5", "loaded_instances": []},
            ],
        )
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="The supplied trend is bullish."))]
        )
        with patch("modules.ai_assistant.OpenAI", return_value=client) as openai_client, patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ) as get:
            assistant = LMStudioAssistant()
            status = assistant.status()
            result = assistant.chat(
                "Explain",
                structured_data={"price": 123.0},
                conversation_history=[{"role": "user", "content": "Earlier question"}],
                max_tokens=42,
            )

        openai_client.assert_called_once_with(
            base_url="http://localhost:1235/v1",
            api_key="lm-studio",
            timeout=90.0,
            max_retries=0,
        )
        client.models.list.assert_called_once_with(timeout=3.0)
        get.assert_called_once_with("http://localhost:1235/api/v1/models", timeout=3.0)
        self.assertTrue(status["connected"])
        self.assertTrue(status["available"])
        self.assertTrue(status["model_loaded"])
        self.assertTrue(status["chat_model"])
        self.assertIn("text-embedding-nomic-embed-text-v1.5", status["models"])
        self.assertEqual(status["model"], model_id)
        self.assertTrue(result["success"])
        self.assertIn("bullish", result["assistant_reply"])
        payload = client.chat.completions.create.call_args.kwargs
        self.assertEqual(payload["model"], model_id)
        self.assertEqual(payload["max_tokens"], 42)
        self.assertEqual(payload["messages"][1]["content"], "Earlier question")
        self.assertIn("price", payload["messages"][-1]["content"])

    def test_lm_studio_reports_downloaded_but_unloaded_model_without_fabricating(self):
        client, native_response = _assistant_fixture(
            ["qwen2.5-1.5b-instruct"],
            [{"type": "llm", "key": "qwen2.5-1.5b-instruct", "loaded_instances": []}],
        )
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ):
            assistant = LMStudioAssistant()
            result = assistant.chat("Summarise.")

        self.assertTrue(assistant.status()["connected"])
        self.assertFalse(assistant.status()["available"])
        self.assertFalse(assistant.status()["model_loaded"])
        self.assertIn("not loaded", result["message"])
        self.assertFalse(result["success"])
        client.chat.completions.create.assert_not_called()

    def test_lm_studio_distinguishes_an_unknown_model_id_from_an_unloaded_model(self):
        client, native_response = _assistant_fixture(
            ["qwen2.5-1.5b-instruct"],
            [{"type": "llm", "key": "qwen2.5-1.5b-instruct", "loaded_instances": []}],
        )
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ):
            assistant = LMStudioAssistant(model="unknown-model")
            result = assistant.chat("Summarise.")

        self.assertFalse(assistant.status()["model_found"])
        self.assertIn("not available", result["message"])
        self.assertNotIn("not loaded", result["message"])
        client.chat.completions.create.assert_not_called()

    def test_lm_studio_reports_connection_failure_without_rule_based_fallback(self):
        client = Mock()
        client.models.list.side_effect = OpenAIError("LM Studio is offline")
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get"
        ) as get:
            assistant = LMStudioAssistant()
            result = assistant.chat("What is the current price?")

        self.assertFalse(assistant.status()["connected"])
        self.assertFalse(result["success"])
        self.assertEqual(result["error_code"], "lm_studio_unavailable")
        self.assertEqual(result["assistant_reply"], "I could not reach the local assistant right now.")
        get.assert_not_called()
        client.chat.completions.create.assert_not_called()

    def test_lm_studio_connection_can_be_retried(self):
        client, native_response = _assistant_fixture(
            ["qwen2.5-1.5b-instruct"],
            [{"type": "llm", "key": "qwen2.5-1.5b-instruct", "loaded_instances": [{"id": "qwen2.5-1.5b-instruct"}]}],
        )
        client.models.list.side_effect = [
            OpenAIError("LM Studio is starting"),
            client.models.list.return_value,
        ]
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ) as get:
            assistant = LMStudioAssistant()
            self.assertFalse(assistant.status()["connected"])

            status = assistant.status(refresh=True)

        self.assertTrue(status["connected"])
        self.assertTrue(status["available"])
        self.assertEqual(client.models.list.call_count, 2)
        get.assert_called_once_with("http://localhost:1235/api/v1/models", timeout=3.0)

    def test_lm_studio_timeout_is_reported(self):
        client, native_response = _assistant_fixture(
            ["qwen2.5-1.5b-instruct"],
            [{"type": "llm", "key": "qwen2.5-1.5b-instruct", "loaded_instances": [{"id": "qwen2.5-1.5b-instruct"}]}],
        )
        client.chat.completions.create.side_effect = APITimeoutError(
            request=httpx.Request("POST", "http://localhost:1235/v1/chat/completions")
        )
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ):
            result = LMStudioAssistant().chat("Explain.")

        self.assertFalse(result["success"])
        self.assertEqual(result["error_code"], "lm_studio_timeout")

    def test_lm_studio_streams_reply_and_recent_history(self):
        class FakeStream:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def __iter__(self):
                return iter(
                    [
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
                        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="there."))]),
                    ]
                )

        client, native_response = _assistant_fixture(
            ["qwen2.5-1.5b-instruct"],
            [{"type": "llm", "key": "qwen2.5-1.5b-instruct", "loaded_instances": [{"id": "qwen2.5-1.5b-instruct"}]}],
        )
        client.chat.completions.create.return_value = FakeStream()
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ):
            assistant = LMStudioAssistant()
            history = [{"role": "user", "content": f"Earlier {i}"} for i in range(8)]
            streamed = "".join(
                assistant.stream_chat(
                    "Current question",
                    structured_data={"status": "HISTORICAL"},
                    max_tokens=24,
                    conversation_history=history,
                )
            )

        self.assertEqual(streamed, "Hello there.")
        payload = client.chat.completions.create.call_args.kwargs
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["max_tokens"], 24)
        self.assertEqual([item["content"] for item in payload["messages"][1:-1]], [f"Earlier {i}" for i in range(2, 8)])
        self.assertEqual(payload["messages"][-1]["role"], "user")

    def test_lm_studio_does_not_treat_embedding_model_as_chat_model(self):
        embedding_model = "text-embedding-nomic-embed-text-v1.5"
        client, native_response = _assistant_fixture(
            [embedding_model],
            [{"type": "embedding", "key": embedding_model, "loaded_instances": [{"id": embedding_model}]}],
        )
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ):
            assistant = LMStudioAssistant(model=embedding_model)

        status = assistant.status()
        self.assertTrue(status["model_found"])
        self.assertTrue(status["model_loaded"])
        self.assertFalse(status["chat_model"])
        self.assertFalse(status["available"])

    def test_lm_studio_auto_selects_loaded_chat_model_not_embedding_model(self):
        embedding_model = "text-embedding-nomic-embed-text-v1.5"
        chat_model = "qwen2.5-1.5b-instruct"
        client, native_response = _assistant_fixture(
            [embedding_model, chat_model],
            [
                {"type": "embedding", "key": embedding_model, "loaded_instances": [{"id": embedding_model}]},
                {"type": "llm", "key": chat_model, "loaded_instances": [{"id": chat_model}]},
            ],
        )
        with patch("modules.ai_assistant.OpenAI", return_value=client), patch(
            "modules.ai_assistant.requests.get", return_value=native_response
        ):
            assistant = LMStudioAssistant(model="")

        self.assertEqual(assistant.status()["model"], chat_model)
        self.assertTrue(assistant.status()["available"])


if __name__ == "__main__":
    unittest.main()