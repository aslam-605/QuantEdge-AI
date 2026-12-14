"""Page 9: Settings and AI configuration."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logging.basicConfig(level=logging.INFO)

from modules.ai_assistant import (  # noqa: E402
    DEFAULT_MODEL,
    create_ai_assistant,
    get_ai_provider_config,
)
from modules.charting import CHART_INDICATORS  # noqa: E402
from modules.market_data import DEFAULT_FEEDS, market  # noqa: E402


@st.cache_resource(show_spinner=False)
def _assistant_for_model(provider: str, base_url: str, model_name: str, model_cache_version: str):
    return create_ai_assistant(
        provider=provider,
        lm_base_url=base_url,
        lm_model=model_name,
    )


def app():
    st.caption("Session preferences for this browser session; trading records remain in SQLite.")
    appearance_tab, data_tab, chart_tab, ai_tab, trading_tab = st.tabs(
        ["Appearance", "Market data", "Charts", "AI models", "Paper trading"]
    )

    with appearance_tab:
        st.subheader("Appearance")
        st.write(f"Current theme: **{st.session_state.get('qe_theme', 'Dark')}**")
        st.caption("Switch Dark / Light in the application header.")
        st.info("The theme toggle changes presentation only; market data and paper-trading records are unchanged.")

    with data_tab:
        st.subheader("Market data")
        refresh_seconds = st.select_slider(
            "Market data cache refresh",
            options=[15, 30, 60, 120, 300],
            value=int(st.session_state.get("qe_refresh_seconds", 30)),
            format_func=lambda value: f"{value} seconds",
        )
        st.session_state["qe_refresh_seconds"] = refresh_seconds
        market.set_cache_ttl(refresh_seconds)
        watchlist = st.multiselect(
            "Default watchlist",
            options=list(DEFAULT_FEEDS),
            default=st.session_state.get("settings", {}).get("watchlist", ["^NSEI", "^NSEBANK", "RELIANCE.NS", "HDFCBANK.NS"]),
            format_func=market.get_symbol_display_name,
        )
        st.session_state.setdefault("settings", {})["watchlist"] = watchlist
        provider_quotes = market.get_quotes(["^NSEI", "^NSEBANK", "NIFTY_FIN_SERVICE.NS"])
        provider_rows = [
            {
                "Instrument": market.get_symbol_display_name(symbol),
                "Status": quote.get("status", "UNAVAILABLE"),
                "Source": quote.get("source", "yfinance daily history"),
                "Timestamp": quote.get("timestamp") or "Unavailable",
            }
            for symbol, quote in provider_quotes.items()
        ]
        st.dataframe(provider_rows, use_container_width=True, hide_index=True)
        st.caption("yfinance daily bars are historical/delayed and are never labeled real-time.")
        st.write(f"Data directory: `{_PROJECT_ROOT / 'data'}`")

    with chart_tab:
        st.subheader("Chart preferences")
        st.session_state["qe_default_chart_indicators"] = st.multiselect(
            "Default visible indicators",
            options=CHART_INDICATORS,
            default=st.session_state.get("qe_default_chart_indicators", ["EMA 9", "EMA 20", "Volume"]),
        )
        st.session_state["qe_default_chart_interval"] = st.selectbox(
            "Default historical timeframe",
            ["1d", "1wk", "1mo"],
            index=["1d", "1wk", "1mo"].index(st.session_state.get("qe_default_chart_interval", "1d")),
        )
        st.caption("Individual charts only offer intervals supported by their selected data source.")

    with ai_tab:
        st.subheader("AI and ML")
        provider_config = get_ai_provider_config()
        provider = provider_config["provider"] or "lm_studio"
        lm_base_url = provider_config["lm_studio_base_url"] or "http://localhost:1235/v1"
        gemini_model = provider_config["gemini_model"] or "gemini-3.8-flash"

        if provider == "lm_studio":
            model_name = st.text_input(
                "LM Studio model ID",
                value=st.session_state.get("lm_studio_model", DEFAULT_MODEL),
                placeholder="Auto-select a model exposed by LM Studio",
                help="Leave blank to auto-select; otherwise enter a model ID available in LM Studio.",
            )
            st.session_state["lm_studio_model"] = model_name
        else:
            model_name = gemini_model
            st.caption(f"Gemini model: `{gemini_model}`")
            st.caption("Gemini credentials are read securely from Streamlit secrets or environment variables.")

        assistant = _assistant_for_model(
            provider,
            lm_base_url,
            model_name,
            f"{provider}:{lm_base_url}:{model_name}",
        )
        status = assistant.status()
        ai_columns = st.columns(2)
        if provider == "gemini":
            ai_columns[0].metric("Gemini API", "Connected" if status["connected"] else "Unavailable")
            model_status = status["model"] if status["available"] else "Unavailable"
            ai_columns[1].metric("Active model", model_status)
            if status.get("error_code") == "gemini_missing_api_key":
                st.warning("GEMINI_API_KEY is not configured.")
            elif status.get("error_code") == "gemini_auth_error":
                st.warning("The configured Gemini API key is invalid or unauthorized.")
            elif status.get("error_code") == "gemini_rate_limit":
                st.warning("Gemini API rate limit exceeded. Wait briefly and retry.")
            elif status.get("error_code") == "gemini_timeout":
                st.warning("Gemini API timed out. Retry the request.")
        else:
            ai_columns[0].metric("LM Studio server", "Connected" if status["connected"] else "Unavailable")
            model_status = "Unavailable"
            if status["model"]:
                if not status["model_found"]:
                    model_status = "Not found"
                elif not status["chat_model"]:
                    model_status = "Not a chat model"
                elif status["model_loaded"] is True:
                    model_status = status["model"]
                elif status["model_loaded"] is False:
                    model_status = "Not loaded"
                elif status["available"]:
                    model_status = "Unverified"
            ai_columns[1].metric("Loaded model", model_status)
        if provider == "lm_studio" and status["models"]:
            st.caption(f"Model IDs reported by LM Studio: {', '.join(status['models'])}")
        ml_settings = st.session_state.setdefault("qe_ml_settings", {"lookahead_days": 5, "bear_threshold": -0.03, "bull_threshold": 0.03})
        ml_columns = st.columns(3)
        ml_settings["lookahead_days"] = ml_columns[0].selectbox("Prediction horizon", [3, 5, 10, 20], index=[3, 5, 10, 20].index(ml_settings.get("lookahead_days", 5)))
        ml_settings["bear_threshold"] = ml_columns[1].number_input("Bear threshold", min_value=-0.20, max_value=-0.005, value=float(ml_settings.get("bear_threshold", -0.03)), step=0.005, format="%.3f")
        ml_settings["bull_threshold"] = ml_columns[2].number_input("Bull threshold", min_value=0.005, max_value=0.20, value=float(ml_settings.get("bull_threshold", 0.03)), step=0.005, format="%.3f")
        st.write(f"Validated model candidate: `{_PROJECT_ROOT / 'models' / 'quantedge_rf_v2.joblib'}`")
        st.caption("The legacy model is preserved. Corrected model training is an explicit action on AI Predictions.")

    with trading_tab:
        st.subheader("Paper-trading defaults")
        st.session_state["qe_brokerage"] = st.number_input(
            "Estimated brokerage per equity order (INR)",
            min_value=0.0,
            value=float(st.session_state.get("qe_brokerage", 20.0)),
            step=1.0,
        )
        st.session_state["qe_option_fees"] = st.number_input(
            "Estimated option-order charges (INR)",
            min_value=0.0,
            value=float(st.session_state.get("qe_option_fees", 0.0)),
            step=1.0,
        )
        st.caption("Defaults affect new simulated orders only; balances and recorded trades are not changed here.")


if __name__ == "__main__":
    app()
