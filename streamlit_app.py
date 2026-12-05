"""
CloudVoice AI - VoIP Telecom Support & NOC Automation Chatbot (Streamlit)

Run locally:
    uv run streamlit run streamlit_app.py
"""

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from voip_graph import AUTO_CREDIT_LIMIT_USD, build_voip_graph, get_provider

st.set_page_config(
    page_title="CloudVoice AI | VoIP NOC Agent",
    page_icon="📞",
    layout="wide",
)

# ------------------------------------------------------------------- session state

if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = MemorySaver()

if "graph" not in st.session_state:
    st.session_state.graph = build_voip_graph(st.session_state.checkpointer)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I'm **CloudVoice AI**, your VoIP Telecom NOC & Support Agent. "
                "Describe a SIP trunk outage, call quality/jitter issue, number porting delay, "
                "billing/toll-fraud dispute, or ask any VoIP configuration question."
            ),
            "meta": None,
        }
    ]

if "ticket_counter" not in st.session_state:
    st.session_state.ticket_counter = 1

if "pending_thread" not in st.session_state:
    st.session_state.pending_thread = None

if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None


def _build_chat_context(limit: int = 6) -> str:
    recent = st.session_state.messages[-limit:]
    lines = []
    for msg in recent:
        role = "Customer" if msg["role"] == "user" else "CloudVoice AI"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def _extract_meta(result: dict) -> dict:
    return {
        "issue_category": result.get("issue_category", ""),
        "severity": result.get("severity", ""),
        "estimated_credit_usd": result.get("estimated_credit_usd", 0),
        "account_or_did": result.get("account_or_did", "unknown"),
        "diagnostics": result.get("diagnostics", []),
        "score": result.get("score", 0),
        "rewrites": result.get("rewrites", 0),
        "trace": result.get("trace", []),
        "outcome": result.get("outcome", ""),
    }


def _run_user_turn(prompt: str):
    st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})

    thread_id = f"voip-ticket-{st.session_state.ticket_counter}"
    st.session_state.ticket_counter += 1
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "user_message": prompt,
        "chat_context": _build_chat_context(),
        "issue_category": "",
        "severity": "low",
        "estimated_credit_usd": 0,
        "needs_diagnostics": False,
        "account_or_did": "unknown",
        "diagnostics": [],
        "trace": [],
        "draft": "",
        "score": 0,
        "review_reason": "",
        "rewrites": 0,
        "human_decision": "",
        "human_note": "",
        "outcome": "",
    }

    with st.spinner("Running LangGraph VoIP workflow (Triage -> Parallel NOC Checks -> QA Review)..."):
        result = st.session_state.graph.invoke(initial_state, config)

    if "__interrupt__" in result:
        req = result["__interrupt__"][0].value
        st.session_state.pending_thread = thread_id
        st.session_state.pending_interrupt = {
            "request": req,
            "meta": _extract_meta(result),
        }
    else:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["draft"],
                "meta": _extract_meta(result),
            }
        )


def _resume_approval(decision: str, note: str):
    thread_id = st.session_state.pending_thread
    if not thread_id:
        return

    config = {"configurable": {"thread_id": thread_id}}
    with st.spinner("Resuming checkpointed LangGraph workflow..."):
        result = st.session_state.graph.invoke(
            Command(resume={"decision": decision, "note": note}),
            config,
        )

    st.session_state.pending_thread = None
    st.session_state.pending_interrupt = None
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["draft"],
            "meta": _extract_meta(result),
        }
    )


# ------------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("📞 CloudVoice AI")
    st.caption("LangGraph VoIP Telecom NOC & Support Agent")

    provider = get_provider()
    if provider == "none":
        st.error(
            "No API key found. Add `GROQ_API_KEY` or `DEEPSEEK_API_KEY` "
            "to `.streamlit/secrets.toml` (or `.env` locally)."
        )
    else:
        st.success(f"Model Provider: **{provider}**")

    st.divider()
    st.subheader("Quick Demo Scenarios")
    demos = {
        "SIP 408 Trunk Down (Auto)": "Our SIP trunk TRK-4402 keeps getting 408 Request Timeout and phones won't register.",
        "Call Quality / Jitter (Auto)": "Users on DID +1-415-555-0192 hear choppy audio and robotic voice during calls.",
        "Toll Fraud $850 Credit (Approval)": "We had unauthorized international calls on trunk TRK-8810 totaling $850. Please freeze international routing and credit our account.",
        "VoIP Firewall Ports (Fast Path)": "What ports and codecs should we allow on our firewall for CloudVoice SIP trunks?",
    }
    for label, text in demos.items():
        if st.button(label, use_container_width=True, disabled=st.session_state.pending_thread is not None):
            st.session_state.queued_prompt = text
            st.rerun()

    st.divider()
    with st.expander("LangGraph Workflow Architecture", expanded=False):
        st.markdown(
            "- **Triage**: Structured classification & entity extraction\n"
            "- **Conditional Routing**: Fast-path FAQ vs. NOC Diagnostics\n"
            "- **Parallel Execution**: SIP Trunk + RTP/QoS + CDR/Billing\n"
            "- **Self-Correction Loop**: Draft -> QA Review -> Rewrite\n"
            f"- **Human-in-the-Loop**: `interrupt()` for critical outages or credits > ${AUTO_CREDIT_LIMIT_USD}"
        )
        try:
            st.code(st.session_state.graph.get_graph().draw_ascii(), language="text")
        except Exception:
            pass

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = st.session_state.messages[:1]
        st.session_state.pending_thread = None
        st.session_state.pending_interrupt = None
        st.session_state.queued_prompt = None
        st.rerun()


# ------------------------------------------------------------------- main UI

st.header("CloudVoice AI — VoIP NOC & Customer Support Desk")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        meta = msg.get("meta")
        if meta:
            with st.expander("NOC Telemetry, QA Review & Execution Trace", expanded=False):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Category", meta["issue_category"])
                c2.metric("Severity", meta["severity"].upper())
                c3.metric("Credit", f"${meta['estimated_credit_usd']}")
                c4.metric("QA Score", f"{meta['score']}/10 (drafts: {meta['rewrites']})")

                if meta["diagnostics"]:
                    st.markdown("**Parallel NOC Diagnostics:**")
                    for d in meta["diagnostics"]:
                        st.markdown(f"- {d}")

                if meta["trace"]:
                    st.markdown("**Graph Execution Trace:**")
                    for step in meta["trace"]:
                        st.markdown(f"- {step}")

                if meta["outcome"]:
                    st.info(meta["outcome"])

# Handle queued demo button prompt
if st.session_state.queued_prompt and provider != "none" and st.session_state.pending_thread is None:
    queued = st.session_state.queued_prompt
    st.session_state.queued_prompt = None
    _run_user_turn(queued)
    st.rerun()

# Handle paused Human-in-the-Loop approval
if st.session_state.pending_interrupt is not None:
    req = st.session_state.pending_interrupt["request"]
    meta = st.session_state.pending_interrupt["meta"]

    with st.container(border=True):
        st.warning(
            f"**NOC Supervisor Approval Required** — Category: `{req['issue_category']}` | "
            f"Severity: `{req['severity'].upper()}` | "
            f"Requested Credit: `${req['estimated_credit_usd']}` | "
            f"Account/DID: `{req['account_or_did']}`"
        )
        if req.get("diagnostics"):
            st.markdown("**Parallel NOC Diagnostics:**")
            for d in req["diagnostics"]:
                st.markdown(f"- {d}")

        st.markdown("**Proposed Draft Response:**")
        st.info(req["draft"])

        with st.expander("Execution Trace so far", expanded=False):
            for step in meta["trace"]:
                st.markdown(f"- {step}")

        supervisor_note = st.text_input(
            "Supervisor Note (optional)",
            placeholder="e.g., Approved one-time goodwill credit; international toll block enabled.",
        )
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve & Send", type="primary", use_container_width=True):
                _resume_approval("approve", supervisor_note)
                st.rerun()
        with col2:
            if st.button("❌ Reject & Escalate to Tier-3", use_container_width=True):
                _resume_approval("reject", supervisor_note)
                st.rerun()

# Chat input
disabled_reason = None
if provider == "none":
    disabled_reason = "Configure GROQ_API_KEY or DEEPSEEK_API_KEY to start chatting."
elif st.session_state.pending_thread is not None:
    disabled_reason = "Please approve or reject the pending NOC Supervisor request above."

user_input = st.chat_input(
    disabled_reason or "Describe your VoIP issue (e.g., SIP 408, jitter, porting, toll fraud)...",
    disabled=disabled_reason is not None,
)
if user_input:
    _run_user_turn(user_input)
    st.rerun()
