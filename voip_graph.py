"""
VoIPNOC AI - LangGraph Telecom / VoIP Support & Automation Agent

Demonstrates all Mission 6 LangGraph capabilities in a Telecom / VoIP domain:
1. Structured Triage & Intent Classification (with_structured_output)
2. Conditional Routing (fast-path FAQ vs. full NOC diagnostics)
3. Parallel Execution (SIP Trunk, RTP/QoS, and CDR/Billing checks in parallel)
4. Self-Correction Loop (Draft -> QA Review -> Rewrite up to MAX_REWRITES)
5. Human-in-the-Loop Approval (interrupt + Command(resume=...) for high credits/critical outages)
6. Checkpointing (MemorySaver) across pause/resume cycles

Supports both Streamlit Cloud (`st.secrets`) and local `.env` files.
"""

import operator
import os
import time
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

# Load local .env if present (safe no-op on Streamlit Cloud)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)

GROQ_MODEL = "openai/gpt-oss-120b"
DEEPSEEK_MODEL = "deepseek-chat"

AUTO_CREDIT_LIMIT_USD = 100
PASS_SCORE = 7
MAX_REWRITES = 2


def _read_secret(name: str) -> str:
    """Read an API key from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st
        if name in st.secrets:
            val = str(st.secrets[name]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(name, "").strip()


def get_provider() -> str:
    if _read_secret("GROQ_API_KEY"):
        return "Groq"
    if _read_secret("DEEPSEEK_API_KEY"):
        return "DeepSeek"
    return "none"


def get_voip_model(temperature: float = 0.0, max_tokens: int = 450):
    """Return the configured chat model using st.secrets or .env."""
    provider = get_provider()
    if provider == "Groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=GROQ_MODEL,
            api_key=_read_secret("GROQ_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )
    if provider == "DeepSeek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=_read_secret("DEEPSEEK_API_KEY"),
            temperature=temperature,
            max_tokens=max_tokens,
        )
    raise RuntimeError(
        "No API key found. Set GROQ_API_KEY or DEEPSEEK_API_KEY in .streamlit/secrets.toml or .env."
    )


# ------------------------------------------------------------------- schemas

class VoipTriage(BaseModel):
    issue_category: Literal[
        "call_quality",
        "sip_registration",
        "number_porting",
        "billing_dispute",
        "general_voip",
    ] = Field(description="Primary VoIP category of the customer's message")
    severity: Literal["low", "medium", "high", "critical"] = Field(
        description="critical for total outage/E911/fraud spike, high for trunk down/porting block, medium for degraded calls/billing, low for general questions"
    )
    estimated_credit_usd: int = Field(
        description="Requested or applicable SLA/refund credit in USD as a whole integer, 0 if none"
    )
    needs_diagnostics: bool = Field(
        description="True if technical NOC/billing diagnostics should run; False only for general VoIP FAQ or greetings"
    )
    account_or_did: str = Field(
        description="Extracted phone number, DID, SIP trunk ID, or 'unknown' if not provided"
    )


class ResponseReview(BaseModel):
    score: int = Field(description="Quality score from 1 to 10")
    reason: str = Field(description="Short critique explaining what is missing or weak")


# ------------------------------------------------------------------- state

class VoipState(TypedDict):
    user_message: str
    chat_context: str
    issue_category: str
    severity: str
    estimated_credit_usd: int
    needs_diagnostics: bool
    account_or_did: str
    diagnostics: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    draft: str
    score: int
    review_reason: str
    rewrites: int
    human_decision: str
    human_note: str
    outcome: str


# ------------------------------------------------------------------- nodes

def triage_node(state: VoipState) -> dict:
    model = get_voip_model(temperature=0.0, max_tokens=300)
    triager = model.with_structured_output(VoipTriage)
    prompt = (
        "You are a Tier-2 VoIP NOC & Telecom Support Triage Engine.\n"
        "Analyze the latest customer message (with optional prior conversation context) and classify it.\n"
        f"Prior context:\n{state.get('chat_context', 'None')}\n\n"
        f"Customer message:\n{state['user_message']}"
    )
    res = triager.invoke(prompt)
    return {
        "issue_category": res.issue_category,
        "severity": res.severity,
        "estimated_credit_usd": max(0, res.estimated_credit_usd),
        "needs_diagnostics": res.needs_diagnostics,
        "account_or_did": res.account_or_did,
        "rewrites": 0,
        "review_reason": "",
        "trace": [
            f"Triage: category={res.issue_category}, severity={res.severity}, "
            f"credit=${max(0, res.estimated_credit_usd)}, diagnostics={res.needs_diagnostics}"
        ],
    }


def route_after_triage(state: VoipState) -> list[str] | str:
    if state["needs_diagnostics"]:
        return ["check_sip_trunk", "check_rtp_qos", "check_cdr_billing"]
    return "draft_response"


def check_sip_trunk(state: VoipState) -> dict:
    time.sleep(0.5)
    cat = state["issue_category"]
    target = state["account_or_did"]
    if cat == "sip_registration":
        finding = f"SIP Trunk ({target}): 408 Request Timeout on UDP/5060; SIP ALG detected on edge NAT; TLS/5061 standby healthy."
    elif cat == "call_quality":
        finding = f"SIP Trunk ({target}): Registered (200 OK), 14 active channels, 0% signalling retransmits."
    elif cat == "number_porting":
        finding = f"SIP Trunk ({target}): Inbound routing pre-provisioned; LNP FOC pending carrier validation."
    else:
        finding = f"SIP Trunk ({target}): Registered (200 OK), primary & failover SBCs reachable."
    return {
        "diagnostics": [finding],
        "trace": ["Parallel check: SIP Trunk & SBC registration"],
    }


def check_rtp_qos(state: VoipState) -> dict:
    time.sleep(0.5)
    cat = state["issue_category"]
    if cat == "call_quality":
        finding = "RTP/QoS Telemetry: MOS 2.8 (degraded), jitter 64ms, packet loss 3.9% on G.711u; DSCP EF (46) stripped upstream."
    elif cat == "sip_registration":
        finding = "RTP/QoS Telemetry: No active media sessions in last 15m; STUN/ICE keepalive failing."
    else:
        finding = "RTP/QoS Telemetry: MOS 4.3, jitter 8ms, packet loss 0.1% (healthy)."
    return {
        "diagnostics": [finding],
        "trace": ["Parallel check: RTP media & QoS telemetry"],
    }


def check_cdr_billing(state: VoipState) -> dict:
    time.sleep(0.5)
    cat = state["issue_category"]
    credit = state["estimated_credit_usd"]
    if cat == "billing_dispute":
        finding = f"CDR & Billing Ledger: Flagged 312 high-rate international calls (+882/+252) outside normal profile; requested credit=${credit}."
    elif cat == "number_porting":
        finding = "CDR & LNP Ledger: Porting order #LNP-4092 in 'CSR Mismatch' state; losing carrier rejected account PIN."
    else:
        finding = f"CDR & Billing Ledger: Account in good standing; 99.94% 30-day completion rate; requested credit=${credit}."
    return {
        "diagnostics": [finding],
        "trace": ["Parallel check: CDR & Billing/LNP ledger"],
    }


def draft_response(state: VoipState) -> dict:
    model = get_voip_model(temperature=0.2, max_tokens=450)
    diag_block = "\n".join(f"- {d}" for d in state.get("diagnostics", [])) or "No NOC diagnostics needed (general VoIP inquiry)."
    critique_note = ""
    if state.get("review_reason"):
        critique_note = f"\n\nIMPORTANT - Fix this QA critique from the previous draft:\n{state['review_reason']}"

    prompt = (
        "You are CloudVoice AI, a senior VoIP Telecom Support Engineer.\n"
        "Write a clear, helpful, well-structured response to the customer.\n"
        "- Reference concrete findings from the diagnostics when present.\n"
        "- Give actionable next steps (e.g., disable SIP ALG / switch to SIP TLS 5061, QoS DSCP 46, CSR PIN update, or credit/fraud lock).\n"
        "- Keep it concise (3-5 sentences or short bullet points).\n\n"
        f"Category: {state['issue_category']} | Severity: {state['severity']} | Account/DID: {state['account_or_did']}\n"
        f"Diagnostics:\n{diag_block}\n\n"
        f"Prior context:\n{state.get('chat_context', 'None')}\n\n"
        f"Customer message:\n{state['user_message']}"
        f"{critique_note}"
    )
    reply = model.invoke(prompt)
    next_rewrite = state.get("rewrites", 0) + 1
    return {
        "draft": reply.content.strip(),
        "rewrites": next_rewrite,
        "trace": [f"Drafted response (attempt {next_rewrite})"],
    }


def review_response(state: VoipState) -> dict:
    model = get_voip_model(temperature=0.0, max_tokens=200)
    reviewer = model.with_structured_output(ResponseReview)
    diag_block = "\n".join(f"- {d}" for d in state.get("diagnostics", [])) or "None"
    prompt = (
        "Score this VoIP customer support draft from 1 to 10.\n"
        "Criteria: (1) accurately uses diagnostic findings if provided, "
        "(2) gives concrete VoIP/telecom next steps, (3) clear and polite tone.\n\n"
        f"Customer message: {state['user_message']}\n"
        f"Diagnostics: {diag_block}\n"
        f"Draft:\n{state['draft']}"
    )
    res = reviewer.invoke(prompt)
    return {
        "score": res.score,
        "review_reason": res.reason,
        "trace": [f"QA Review: score {res.score}/10 ({res.reason})"],
    }


def route_after_review(state: VoipState) -> str:
    if state["score"] >= PASS_SCORE or state["rewrites"] >= MAX_REWRITES:
        return "check_escalation"
    return "draft_response"


def check_escalation(state: VoipState) -> dict:
    return {}


def needs_human_approval(state: VoipState) -> str:
    if (
        state["severity"] == "critical"
        or state["estimated_credit_usd"] > AUTO_CREDIT_LIMIT_USD
        or (state["issue_category"] == "number_porting" and state["severity"] in ("high", "critical"))
    ):
        return "human_approval"
    return "finalize_auto"


def human_approval(state: VoipState) -> dict:
    payload = {
        "question": "NOC Supervisor Approval Required",
        "issue_category": state["issue_category"],
        "severity": state["severity"],
        "estimated_credit_usd": state["estimated_credit_usd"],
        "account_or_did": state["account_or_did"],
        "diagnostics": state.get("diagnostics", []),
        "draft": state["draft"],
    }
    decision_data = interrupt(payload)
    if isinstance(decision_data, dict):
        decision = decision_data.get("decision", "approve")
        note = decision_data.get("note", "")
    else:
        decision = str(decision_data)
        note = ""
    return {
        "human_decision": decision,
        "human_note": note,
        "trace": [f"Human supervisor decision: {decision}" + (f" ({note})" if note else "")],
    }


def after_human(state: VoipState) -> str:
    if state.get("human_decision") == "approve":
        return "finalize_approved"
    return "finalize_rejected"


def finalize_auto(state: VoipState) -> dict:
    return {
        "outcome": "Resolved automatically by CloudVoice AI.",
        "trace": ["Completed automatically"],
    }


def finalize_approved(state: VoipState) -> dict:
    note = state.get("human_note", "").strip()
    extra = f"\n\n**NOC Supervisor Note:** {note}" if note else ""
    return {
        "draft": state["draft"] + extra,
        "outcome": f"Approved by NOC Supervisor (credit=${state['estimated_credit_usd']}, severity={state['severity']}).",
        "trace": ["Completed after NOC Supervisor approval"],
    }


def finalize_rejected(state: VoipState) -> dict:
    note = state.get("human_note", "").strip()
    reason = f" Reason: {note}" if note else ""
    return {
        "draft": (
            "Your request has been reviewed by our VoIP NOC Supervisor and escalated to Tier-3 Engineering "
            f"for manual verification before any credit or routing change is applied.{reason}"
        ),
        "outcome": "Rejected / escalated to Tier-3 Engineering by NOC Supervisor.",
        "trace": ["Escalated to Tier-3 after supervisor rejection"],
    }


# ------------------------------------------------------------------- builder

def build_voip_graph(checkpointer=None):
    builder = StateGraph(VoipState)

    builder.add_node("triage", triage_node)
    builder.add_node("check_sip_trunk", check_sip_trunk)
    builder.add_node("check_rtp_qos", check_rtp_qos)
    builder.add_node("check_cdr_billing", check_cdr_billing)
    builder.add_node("draft_response", draft_response)
    builder.add_node("review_response", review_response)
    builder.add_node("check_escalation", check_escalation)
    builder.add_node("human_approval", human_approval)
    builder.add_node("finalize_auto", finalize_auto)
    builder.add_node("finalize_approved", finalize_approved)
    builder.add_node("finalize_rejected", finalize_rejected)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route_after_triage,
        ["check_sip_trunk", "check_rtp_qos", "check_cdr_billing", "draft_response"],
    )
    builder.add_edge("check_sip_trunk", "draft_response")
    builder.add_edge("check_rtp_qos", "draft_response")
    builder.add_edge("check_cdr_billing", "draft_response")

    builder.add_edge("draft_response", "review_response")
    builder.add_conditional_edges(
        "review_response",
        route_after_review,
        {"draft_response": "draft_response", "check_escalation": "check_escalation"},
    )
    builder.add_conditional_edges(
        "check_escalation",
        needs_human_approval,
        {"human_approval": "human_approval", "finalize_auto": "finalize_auto"},
    )
    builder.add_conditional_edges(
        "human_approval",
        after_human,
        {"finalize_approved": "finalize_approved", "finalize_rejected": "finalize_rejected"},
    )
    builder.add_edge("finalize_auto", END)
    builder.add_edge("finalize_approved", END)
    builder.add_edge("finalize_rejected", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
