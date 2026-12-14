"""Page 6: AI Market Assistant (LM Studio)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

logging.basicConfig(level=logging.INFO)

from modules.ai_assistant import DEFAULT_MODEL, LMStudioAssistant  # noqa: E402

@st.cache_resource(show_spinner=False)
def _assistant_for_model(model_name: str, model_cache_version: str):
    return LMStudioAssistant(model=model_name)

CONTEXTS = [
    "market_trends",
    "technical_indicators",
    "ml_predictions",
    "options_chain",
    "options_greeks",
    "order_blocks_fvg",
    "trading_signals",
    "market_summary",
    "stock_performance",
    "custom",
]


def app():
    assistant = _assistant_for_model(st.session_state.get("lm_studio_model", DEFAULT_MODEL), DEFAULT_MODEL)
    status = assistant.status()
    if not status["available"] and st.button("Retry assistant connection", key="retry_assistant_connection"):
        status = assistant.status(refresh=True)

    history = st.session_state.setdefault("qe_chat_history", [])
    header, state, clear = st.columns([5, 2, 1], vertical_alignment="center")
    with header:
        st.subheader("QuantEdge Assistant")
        st.caption("Ask about the selected market analysis. Replies stream as they’re generated.")
    with state:
        if status["available"]:
            state_text = f"● {status['model']}"
            if status["model_loaded"] is None:
                state_text += " (load state unverified)"
        elif not status["connected"]:
            state_text = "○ LM Studio offline"
        elif status["model"] and not status["model_found"]:
            state_text = f"○ Model {status['model']} not found"
        elif status["model_found"] and not status["chat_model"]:
            state_text = f"○ {status['model']} is not a chat model"
        elif status["model"] and status["model_loaded"] is False:
            state_text = f"○ Load {status['model']} in LM Studio"
        else:
            state_text = "○ No loaded chat model"
        st.caption(state_text)
    with clear:
        if st.button("New chat", icon=":material/add:", use_container_width=True):
            history.clear()
            st.session_state.pop("qe_last_ai_insight", None)
            st.rerun()

    if not status["available"]:
        if not status["connected"]:
            st.warning(f"Cannot connect to LM Studio at {status['api_url']}. Start its local server, then retry.")
        elif status["model"] and not status["model_found"]:
            available_models = f" Available IDs: {', '.join(status['models'])}." if status["models"] else ""
            st.warning(f"Model ID '{status['model']}' is not available in LM Studio.{available_models}")
        elif status["model_found"] and not status["chat_model"]:
            chat_models = f" Chat model IDs: {', '.join(status['chat_models'])}." if status["chat_models"] else ""
            st.warning(f"Model '{status['model']}' cannot be used for chat.{chat_models}")
        elif status["model"] and status["model_loaded"] is False:
            st.warning(f"Model '{status['model']}' is available but not loaded in LM Studio. Load it, then retry.")
        elif status["models"]:
            st.warning(f"No model is loaded for chat. Available model IDs: {', '.join(status['models'])}.")
        else:
            st.warning("LM Studio is connected but has no available chat models.")
    elif status["model_loaded"] is None:
        st.caption("LM Studio's OpenAI API lists this model, but its loaded state could not be verified.")

    selected_instrument = st.session_state.get("qe_selected_instrument", "No instrument selected")
    data_context = st.session_state.get("qe_analysis_payload")
    if data_context is None:
        data_context = st.session_state.get("qe_market_snapshot", {})
    st.caption(f"Analysis context: {selected_instrument} · Python-calculated values are the source of market facts.")
    with st.expander("Conversation settings", expanded=False):
        context = st.selectbox("Answer style", CONTEXTS, index=CONTEXTS.index("market_summary"))

    for item in history[-20:]:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    if not history:
        st.markdown("### What would you like to understand?")
        st.write("Ask a follow-up or start with one of these:")
        suggested = [
            "Summarise the current market analysis",
            "Explain the current signal and its risks",
            "What does this technical indicator mean?",
        ]
        prompt_columns = st.columns(len(suggested))
        for column, suggestion in zip(prompt_columns, suggested):
            if column.button(
                suggestion,
                key=f"assistant_suggestion_{suggestion}",
                use_container_width=True,
                disabled=not status["available"],
            ):
                st.session_state["qe_pending_chat_question"] = suggestion
                st.rerun()

    prompt = st.chat_input(
        "Message QuantEdge Assistant…",
        disabled=not status["available"],
    )
    if st.session_state.get("qe_pending_chat_question"):
        prompt = st.session_state.pop("qe_pending_chat_question")
    if prompt:
        prior_messages = history[-6:]
        history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        answer = ""
        failure = None
        with st.chat_message("assistant"):
            try:
                with st.spinner("Generating response with LM Studio..."):
                    answer = st.write_stream(
                        assistant.stream_chat(
                            prompt,
                            context=context,
                            structured_data=data_context,
                            max_tokens=256,
                            conversation_history=prior_messages,
                        )
                    )
            except Exception as exc:
                failure = str(exc)
                st.error(f"The assistant could not complete this reply: {failure}")
        if answer:
            history.append({"role": "assistant", "content": answer})
            st.session_state["qe_last_ai_insight"] = answer
        elif failure:
            history.append({"role": "assistant", "content": f"Reply failed: {failure}"})
        history[:] = history[-20:]

    st.caption("Local AI · No trades are executed. Verify market values and treat model explanations as fallible.")


if __name__ == "__main__":
    app()
