"""
LegisYukti Agent - LangGraph-based RAG System for Indian Law

This module implements a sophisticated legal research agent using LangGraph state machines.
The agent orchestrates the complete RAG pipeline: query routing → legal research → response generation → quality auditing.

Key Components:
- ChatState: TypedDict managing conversation state and metadata
- verify_citations_node: Post-generation audit for legal accuracy
- retrieve_legal_context: Tool for searching legal documents
- generate_response_node: Final answer synthesis with statutory grounding
- call_tools_and_save_context: Tool execution and context management
- chat_node: Intelligent routing and law classification
- evaluate_response_node: Quality scoring and feedback generation
"""

import os
import re
import time
from loguru import logger
import contextvars
import uuid
from concurrent.futures import ThreadPoolExecutor
from .engine import get_retriever, get_law_names, hyde_candidates, RETRIEVAL_K
from .telemetry import timed_node, span
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from .config import NO_CONTEXT_MSG, llm, fast_llm, dispatch_llm
from .utils import clean_feedback, prune_legal_context
from typing import Annotated, Optional, TypedDict, Union
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from .prompts import get_hyde_prompt, get_repair_prompt
from .prompts import get_qa_prompt, get_auditor_prompt, get_chat_persona_prompt, get_followup_classifier_prompt, get_router_prompt

# Core state management for the legal conversation graph
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # Conversation history with automatic merging
    context: list[str]  # Retrieved legal context snippets
    evaluation_score: int  # Quality score (0-10) from auditor
    evaluation_feedback: str  # Detailed feedback on response quality
    retry_count: int  # Number of regeneration attempts
    law_filter: Optional[str]  # Targeted legal act filter for search
    intent: str  # Query classification: "LEGAL", "CHAT" or "HARMFUL"
    is_followup: bool  # Whether this is a follow-up question


@timed_node
def verify_citations_node(state: ChatState):
    """
    Citation Verification Auditor - Ensures legal responses are grounded in actual statutes.

    This critical quality control node audits AI-generated legal advice against retrieved context.
    It prevents hallucinations by cross-referencing citations with verified legal sources.

    Process:
    1. Extract the proposed legal advice from conversation
    2. Prune retrieved context to manageable size (6000 chars)
    3. Use fast LLM to audit for accuracy and proper citations
    4. Return either verified response or corrected version

    Args:
        state: Current conversation state with messages and context

    Returns:
        Updated state with verified/corrected legal response
    """
    logger.info("🛡️ Auditor: Starting citation verification process...")

    proposed_advice = state["messages"][-1].content
    if AUDITOR_MODE == "off":
        body, tail = split_tail(proposed_advice)
        return {"messages": [AIMessage(content=body.rstrip() + (tail or DISCLAIMER_TEXT))]}
    raw_context = "\n\n".join(state.get("context", []))
    context_used = prune_legal_context(raw_context, max_chars=CONTEXT_CHARS)

    start_time = time.time()
    try:
        chain = get_auditor_prompt() | fast_llm
        humans = [m.content for m in state["messages"] if isinstance(m, HumanMessage)]
        audit_result = chain.invoke({
            "question": humans[-1] if humans else "",   # the auditor needs the incident date
            "advice": proposed_advice,
            "context": context_used
        })
        duration = time.time() - start_time

        audit_text = (audit_result.content or "").strip()
        cut_off = (audit_result.response_metadata or {}).get("finish_reason") == "length"
        body, tail = split_tail(proposed_advice)

        # VERDICT-BASED RESPONSE HANDLING. Fail safe: anything but a complete 🚨 rewrite
        # keeps the big model's answer (an unformatted, empty or cut-off audit used to
        # REPLACE the answer).
        if audit_text.startswith("🚨") and not cut_off and AUDITOR_MODE == "rewrite":
            refined = re.sub(r"^🚨\s*(\*\*)?\s*REFINED ADVICE\s*(\*\*)?:?", "", audit_text, flags=re.I).strip()
            refined = re.sub(r"^(The provided advice is sound|I have corrected).*?\n+", "", refined, flags=re.IGNORECASE).strip()
            refined, _ = split_tail(refined)          # drop any footer the auditor invented
            if len(refined) >= 200:
                logger.warning(f"🚨 Auditor: Hallucination corrected in {duration:.2f}s.")
                return {"messages": [AIMessage(content=refined.rstrip() + (tail or DISCLAIMER_TEXT))]}
        if audit_text.startswith("🚨"):
            logger.warning(f"🚨 Auditor flagged the answer ({'cut off' if cut_off else AUDITOR_MODE} mode); "
                           f"keeping it: {audit_text[:160]!r}")
        elif audit_text.startswith("✅"):
            logger.success(f"✅ Auditor: Citations verified in {duration:.2f}s.")
        else:
            logger.info("🛡️ Auditor: no verdict (empty/unformatted/cut off); keeping the answer.")
        return {"messages": [AIMessage(content=body.rstrip() + (tail or DISCLAIMER_TEXT))]}

    except Exception as e:
        logger.warning(f"⚠️ Auditor bypassed due to API error: {str(e)}")
        # On audit failure, pass through original advice rather than crash
        return {"messages": [state["messages"][-1]]}

# Optional floor on the reranker score. Default 0: the old absolute thresholds
# (0.12 civil / 0.22 criminal when filtered) threw away more expected sections than
# anything else (eval/core/check_retrieval: oracle-filter hit rate 0.51 -> 0.23).
# A floor, if any, is set from the score distribution that check reports.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0"))

# Auditor: "rewrite" = the small model may replace the answer with its corrected version;
# "flag" = it only judges (verdict logged), the big model's answer is kept;
# "off" = no LLM call. A/B on 76 goldens (core-v3c vs core-v3c-flag): rewriting gave no
# measurable gain (citation precision 0.60 vs 0.61, invented 4 vs 2) while the small
# model replaced the big model's answer; flag leaves answers identical to off but costs
# ~4.8K tokens per question (half the small model's budget). Default: off.
AUDITOR_MODE = os.getenv("AUDITOR_MODE", "off").strip().lower()

# Scorer / quality badge: "verify" (default) = deterministic badge, the share of cited
# sections found in the retrieved statute text (no LLM call); "score" = small-model 0-10
# score; "retry" = small-model score + regenerate when < 6. Stage 2: no small model could
# rate a correct answer above the same answer with a fake section number (best 65 %,
# chance 50 %), so the LLM score was dropped as the default.
# Earlier, the retry loop: A/B on 76 goldens (core-v3d vs
# core-v3d-noscorer): the retry gave no measurable gain (citation precision 0.57 vs 0.64,
# paired 95% CI of the difference [-0.01, +0.15], within the run-to-run noise floor)
# while doubling latency (p50 30 s -> 16 s without it) and LLM calls (7.2 -> 5.1).
SCORER_MODE = os.getenv("SCORER_MODE", "verify").strip().lower()

DISCLAIMER_TEXT = (
    "\n\n---\n"
    "**Disclaimer:** *This response is generated by an AI research assistant based on "
    "available legal documents in public domain. It does not "
    "constitute formal legal advice. Laws are subject to specific judicial interpretations. "
    "Consult with a qualified legal professional before taking action.*"
)
_TAIL = re.compile(r"\n\n\*\*Verified Sources Analyzed:\*\*|\n\n---\n\*\*Disclaimer", re.I)


def split_tail(text: str) -> tuple[str, str]:
    """(answer body, 'Verified Sources' footer + disclaimer). Code adds the tail, so any
    node that rewrites the body must carry it over rather than trust an LLM to keep it."""
    m = _TAIL.search(text or "")
    return (text[:m.start()], text[m.start():]) if m else (text or "", "")

_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"


def incident_before_bns(question: str) -> bool:
    """Does the question date an incident before 1 July 2024 (when BNS/BNSS/BSA began)?
    Any year up to 2023, or January-June 2024. Was: only the literal years 2020-2023."""
    q = question.lower()
    years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", q)]
    if any(y <= 2023 for y in years):
        return True
    return bool(re.search(rf"\b(?:{_MONTHS})[a-z]*\.?\s+(?:\d{{1,2}},?\s+)?2024\b", q)) and not re.search(
        r"\b(?:jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(?:\d{1,2},?\s+)?2024\b", q)
MAX_REFERENCES = 10
# Context budget (eval experiment 1, README › Evaluation). Chunks are at most 1,200 characters plus a
# breadcrumb, so 1,500 sends each reranked chunk whole; the old 700 cut up to 40% of every chunk,
# and the passage an answer needed reached the model only ~half the time (key-point recall 0.48).
# 16,000 fits all 10 references (the old 6,000 always cut the last ones).
REFERENCE_CHARS = int(os.getenv("REFERENCE_CHARS", "1500"))
CONTEXT_CHARS = int(os.getenv("CONTEXT_CHARS", "16000"))
# Retriever v2 (eval experiment 2, README › Evaluation): the last HYDE_SLOTS of the 10 references go to
# chunks found only by a HyDE passage; the app's own top 10 - HYDE_SLOTS are kept unchanged, so
# nothing it already ranks highly can be pushed out (merging and re-ranking both pools lost TPA
# s.52 on the test split). 0 turns HyDE off.
HYDE_SLOTS = int(os.getenv("HYDE_SLOTS", "3"))
# Targeted repair (README › Evaluation): on | off
REPAIR_MODE = os.getenv("REPAIR_MODE", "on").strip().lower()


def hyde_passage(question: str) -> str:
    """The small model writes the statute passage that would answer the question."""
    return fast_llm.invoke(get_hyde_prompt().format(question=question)).content.strip()


def add_hyde_slots(docs, passage: str, law_filter) -> list:
    """Keep the app's top (MAX_REFERENCES - HYDE_SLOTS); fill the rest with HyDE-only chunks."""
    keep = list(docs[:MAX_REFERENCES - HYDE_SLOTS])
    seen = {d.page_content[:200] for d in keep}
    extra = [d for d in hyde_candidates(passage, law_filter) if d.page_content[:200] not in seen][:HYDE_SLOTS]
    return keep + extra


def select_references(docs) -> list[str]:
    """Reranked chunks -> the reference blocks the answer prompt sees (shared with eval/)."""
    refs = []
    for doc in docs[:MAX_REFERENCES]:
        if doc.metadata.get("relevance_score", 0.0) < MIN_RERANK_SCORE:
            continue
        law_ref = doc.metadata.get("law_name", "Unknown Law").upper()
        section = doc.metadata.get("section", "N/A")
        text = doc.page_content.strip()
        cut = text[:REFERENCE_CHARS]
        refs.append(f"--- VERIFIED REFERENCE: {law_ref} (Section {section}) ---\n"
                    f"{cut}{'...' if len(cut) < len(text) else ''}\n")
    return refs


@tool
def retrieve_legal_context(query: str, law_filter: Optional[Union[str, list[str]]] = None):
    """
    High-density legal document search tool with intelligent filtering and fallback logic.

    This tool performs semantic search across the Indian legal knowledge base using
    hybrid retrieval (dense + sparse) with contextual compression and reranking.

    Features:
    - Multi-query expansion for comprehensive search
    - Payload filtering by legal act (e.g., "BNS", "CPC")
    - Dynamic thresholding based on query complexity
    - Succession law redirection (ISA over HSA)
    - Civil vs Criminal domain sanitization
    - Global fallback for failed filtered searches

    Args:
        query: User's legal question
        law_filter: Optional filter for specific legal acts

    Returns:
        Formatted string of verified legal references with citations
    """
    logger.info(f"🔍 AI is investigating: '{query}' | Filter: {law_filter}")

    active_filter = None

    # INTELLIGENT FILTERING LOGIC
    # Optimize search strategy based on filter complexity
    if isinstance(law_filter, list):
        if len(law_filter) > 2:
            # Skip filtered search for complex multi-act queries to save time
            active_filter = None
            logger.info("🚀 High complexity detected: Using Global Search for speed.")
        elif len(law_filter) > 0:
            # Search ALL detected Acts (Qdrant MatchAny), not just the first: with only
            # law_filter[0], "landlord ... flat" searched the Succession Act alone.
            active_filter = law_filter if len(law_filter) > 1 else law_filter[0]
    else:
        # Single string filter or None
        active_filter = law_filter

    # CLEAN CONSOLIDATED QUERIES
    # Remove internal consolidation markers from multi-query expansion
    search_query = query.split(" | ")[0] if " | " in query else query

    # Exact-match cache (src/cache.py): the same search text and Act filter within the hour
    # reuses the references instead of re-running rewrites, HyDE, Qdrant and the reranker.
    from .cache import retrieval_cache
    cache_key = retrieval_cache.key(search_query, active_filter,
                                    (MAX_REFERENCES, REFERENCE_CHARS, HYDE_SLOTS, RETRIEVAL_K))
    cached = retrieval_cache.get(cache_key)
    if cached is not None:
        logger.info("⚡ Retrieval cache hit.")
        return cached

    start_time = time.time()
    # HyDE passage in parallel with the normal retrieval (one small-model call), so it adds little latency
    hyde_pool = ThreadPoolExecutor(max_workers=1) if HYDE_SLOTS > 0 else None
    # copy_context: the thread inherits the run's callbacks, so tracing and the eval's
    # LLM-call / token counters see the HyDE call (they missed it in experiment 2)
    hyde_future = (hyde_pool.submit(contextvars.copy_context().run, hyde_passage, search_query)
                   if hyde_pool else None)
    used_filter = active_filter
    with span("retrieval:primary"):
        docs = get_retriever(fast_llm, law_name_filter=active_filter).invoke(search_query)

    # GLOBAL FALLBACK: If filtered search returns insufficient results
    # NOTE: this re-runs the ENTIRE pipeline - multi-query expansion (an LLM call),
    # the hybrid searches, and the cross-encoder rerank. It roughly doubles retrieval
    # latency whenever a filtered search comes back empty, so the trace records it
    # separately to show how often that happens.
    if not docs:
        logger.warning("⚠️ High-density filter returned insufficient context. Re-executing Global Search.")
        with span("retrieval:fallback-global"):
            docs = get_retriever(fast_llm, law_name_filter=None).invoke(search_query)
        used_filter = None

    if hyde_future is not None:
        try:
            with span("retrieval:hyde"):
                docs = add_hyde_slots(docs, hyde_future.result(timeout=60), used_filter)
        except Exception as exc:          # HyDE is an extra: a failure must not cost the answer
            logger.warning(f"⚠️ HyDE skipped: {type(exc).__name__}: {exc}")
        finally:
            hyde_pool.shutdown(wait=False)

    duration = time.time() - start_time
    logger.info(f"⏱️ Retrieval completed in {duration:.2f}s. Evaluating {len(docs)} candidates...")

    verified_references = select_references(docs)
    if not verified_references and active_filter is not None:
        logger.warning("⚠️ Filtered search kept nothing. Re-executing Global Search.")
        with span("retrieval:fallback-global"):
            verified_references = select_references(
                get_retriever(fast_llm, law_name_filter=None).invoke(search_query))

    logger.success(f"⚖️ Found {len(verified_references)} high-confidence snippets.")
    result = "\n\n".join(verified_references)
    retrieval_cache.set(cache_key, result)
    return result

def repair_unsupported(answer: str, context: str) -> str:
    """One narrow edit by the big model, then a code check (guardrails.repair_accepted); the
    original is kept on any doubt. Tagged "nostream" so its tokens don't reach the streamed
    draft; the delivered answer is read from the saved message. The big model, not the small
    one: it rewrites a whole answer (p50 ~1,300 tokens) within its reply budget."""
    from .guardrails import drop_flagged_general, repair_accepted, unverified_citations
    bad = unverified_citations(answer, context) if REPAIR_MODE == "on" and context else []
    if not bad:
        return answer
    try:
        with span("generate:repair"):
            prompt = get_repair_prompt().format(answer=answer, sections=", ".join(f"s.{n}" for n in bad))
            repaired = (llm.invoke(prompt, config={"tags": ["nostream"]}).content or "").strip()
            # The model sometimes echoes the prompt's wrapper; never let it reach the user.
            repaired = re.sub(r"^\s*(?:ANSWER:\s*|<answer>\s*)", "", repaired)
            repaired = re.sub(r"\s*</answer>\s*$", "", repaired).strip()
            # ...and a sentence copied, number and all, into the labelled part is removed there.
            repaired = drop_flagged_general(repaired, bad)
    except Exception as exc:                      # the repair is an extra: never cost the answer
        logger.warning(f"⚠️ Repair skipped: {type(exc).__name__}: {exc}")
        return answer
    if repair_accepted(answer, repaired, context):
        logger.info(f"🩹 Repair accepted: unsupported {bad} -> {unverified_citations(repaired, context)}")
        return repaired
    logger.info(f"🩹 Repair rejected by the code check; keeping the original (unsupported {bad}).")
    return answer


@timed_node
def generate_response_node(state: ChatState):
    """
    Final Legal Response Synthesis - Combines retrieved context with statutory expertise.

    This node generates the final legal advice by synthesizing verified context with
    specialized legal knowledge. It handles both legal queries and general conversation,
    with special logic for follow-up questions and temporal legal considerations.

    Process:
    1. Determine query intent (legal vs general chat)
    2. For chat: Use persona-guided response
    3. For legal: Synthesize advice with statutory grounding
    4. Add temporal hints for pre-2024 incidents
    5. Include source citations and disclaimers

    Args:
        state: Conversation state with context and metadata

    Returns:
        State update with final synthesized response
    """
    intent = state.get("intent", "LEGAL")
    is_followup = state.get("is_followup", False)

    # HANDLE GENERAL CONVERSATION WITH LEGAL PERSONA
    if intent == "CHAT":
        logger.info("👋 Pivot: Handling small talk with Persona Guardrail.")
        last_msg = state["messages"][-1].content

        # Use specialized persona prompt to keep AI focused on legal expertise
        chat_prompt = get_chat_persona_prompt()
        response_content = fast_llm.invoke(
            chat_prompt.format(user_input=last_msg)
        ).content
        return {
            "messages": [AIMessage(content=response_content)],
            "evaluation_score": 10,  # Auto-pass for non-legal chat
            "evaluation_feedback": "Professional pivot delivered."
        }

    # LEGAL RESPONSE SYNTHESIS
    logger.info("📝 Final Answer: Synthesizing legal guidance...")

    # Count references for logging
    raw_context = state.get("context", [])
    # Prune context to stay within token limits while preserving legal integrity
    full_context = prune_legal_context(raw_context, max_chars=CONTEXT_CHARS)

    # Extract question for logging and temporal analysis
    try:
        question = [m.content for m in state["messages"] if isinstance(m, HumanMessage)][-1]
        # Temporal guardrail: an incident before 1 July 2024 is governed by IPC/CrPC/IEA
        is_old_law = incident_before_bns(question)
    except (IndexError, AttributeError, StopIteration):
        question = "the user's request"
        is_old_law = False

    logger.info(f"📊 CONTEXT READY: {len(full_context)} chars. Question: '{question[:50]}...'")

    if NO_CONTEXT_MSG in full_context or not full_context.strip():
        logger.warning(f"⚠️ No context found for: '{question[:50]}...'")
        return {"messages": [AIMessage(content="I'm sorry, I couldn't find a high-confidence reference.")]}

    logger.debug(f"📚 Synthesizing from {len(full_context)} verified snippets")

    # ENHANCED QUESTION WITH TEMPORAL AND FOLLOWUP CONTEXT
    temporal_hint = (" (Note: the incident is before 1 July 2024, so IPC / CrPC / Indian Evidence Act"
                     " govern it; give the BNS / BNSS / BSA equivalent for reference)") if is_old_law else ""
    followup_instruction = "\n(Instruction: This is a follow-up question. Use the provided context and previous discussion to clarify or expand.)" if is_followup else ""

    chain = get_qa_prompt() | llm
    start_time = time.time()
    response = chain.invoke({
        "context": full_context,
        "question": f"{question}{temporal_hint}{followup_instruction}"
    })

    # (Removed: "emergency mapping" re-asked the big model with NO system prompt whenever an
    # answer contained "I cannot" etc. - so the scope, temporal and succession rules were
    # dropped exactly when the model had correctly said the library doesn't cover the
    # question. Eval core-v3d: 9 triggers, most of the big model's cut-off replies, and the
    # general-knowledge Hindu Succession Act answer.)

    # TARGETED REPAIR (only when the code finds unsupported section numbers in the main answer)
    response.content = repair_unsupported(response.content, full_context)

    # SOURCE CITATION ASSEMBLY
    # Extract unique source names from verified reference markers
    sources = set()
    source_matches = re.findall(r"VERIFIED REFERENCE:\s*([^(|\n]+)", full_context)
    for s in source_matches:
        sources.add(s.strip())

    # Format source footer if sources found
    source_footer = "\n\n**Verified Sources Analyzed:**\n" + "\n".join([f"• {s}" for s in sorted(sources)]) if sources else ""

    # MANDATORY LEGAL DISCLAIMER (added by code, carried over by the auditor)
    disclaimer = DISCLAIMER_TEXT

    # Assemble final response with sources and disclaimer
    response.content += source_footer
    response.content += disclaimer
    # Output guardrail (was in app.py; here so the app and the eval see the same answer):
    # a note when a section cited in the main answer isn't in the retrieved text.
    from .guardrails import check_output, general_temporal_fix
    response.content, _ = check_output(response.content, full_context)
    # Temporal guardrail for the labelled general-knowledge part (written from memory)
    response.content, _ = general_temporal_fix(response.content, is_old_law)

    logger.success(f"⚖️ Final response generated in {time.time() - start_time:.2f}s")

    return {"messages": [response]}

@timed_node
def call_tools_and_save_context(state: ChatState):
    """Simple Tool Node: Runs the tool and saves context."""
    last_msg = state["messages"][-1]
    new_contexts = []
    tool_msgs = []

    # Check if the LLM actually called the tool
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        for tool_call in last_msg.tool_calls:
            # Manually trigger your @tool
            result_str = retrieve_legal_context.invoke(tool_call["args"])
            
            # Save the text for the final_answer node
            new_contexts.append(result_str)
            
            # Required: Add a ToolMessage so the graph knows the tool finished
            tool_msgs.append(ToolMessage(
                tool_call_id=tool_call["id"],
                content="Context stored."
            ))

    # Return the state update
    return {
        "messages": tool_msgs,
        "context": new_contexts
    }

@timed_node
def chat_node(state: ChatState):
    """Identifies the correct law for filtering and enforces tool-call efficiency."""
    logger.info("🧠 Agent: Analyzing conversation state...")

    # 1. LAW ROUTING LOGIC: Determine the law filter based on the latest user message
    user_query = state["messages"][-1].content.lower()
    law_filter = None
    routing_confidence = "LOW"

    # Act menu = the statutes actually in the vector store, so a new or updated
    # statute needs only re-ingestion, no code change. Falls back to the keyword
    # map's Acts if Qdrant can't be reached.
    try:
        LEGAL_LIBRARY = list(get_law_names())
    except Exception as e:
        logger.warning(f"⚠️ Could not read statutes from the vector store ({e}); using keyword-map Acts.")
        LEGAL_LIBRARY = []

    # Routing Map with hardcoded abbreviations to prevent hallucinations
    routing_map = {
        "BHARATIYA NYAYA SANHITA BNS 2023": ["bns", "theft", "murder", "assault", "rape", "crime", "punishment", "cheating"],
        "BHARATIYA NAGARIK SURAKSHA SANHITA BNSS 2023": ["bnss", "fir", "arrest", "bail", "summons", "investigation", "police"],
        "BHARATIYA SAKSHYA ADHINIYAM BSA 2023": ["bsa", "evidence", "witness", "testimony"],
        "CODE OF CIVIL PROCEDURE CPC 1908": ["cpc", "plaint", "written statement", "summons", "jurisdiction", "stay of suit", "injunction"],
        # "will"/"flat"/"share" removed: "Will a court...", "my flat" (tenancy) and "share my photos"
        # misrouted to the Succession Act. Will-making is matched as a noun phrase instead.
        "INDIAN SUCCESSION ACT 1925": ["inheritance", "succession", "a will", "my will", "the will", "his will", "her will",
                                       "father's will", "mother's will", "testator", "probate", "intestate"],
        # "maintenance"/"custody" removed: parents' maintenance is BNSS s.144; "in custody" is arrest.
        "THE HINDU MARRIAGE ACT 1955": ["divorce", "alimony", "hindu marriage", "child custody", "conjugal"],
        "SPECIAL MARRIAGE ACT 1954": ["special marriage", "court marriage", "inter-religion marriage", "inter-faith marriage", "interfaith marriage", "civil marriage"],
        "THE INDIAN CONTRACT ACT 1872": ["agreement", "breach", "contract", "consideration"],
        "TRANSFER OF PROPERTY ACT 1882": ["sale", "gift", "mortgage", "lease", "possession", "tenant", "landlord", "evict", "eviction", "rent"],
        "REGISTRATION ACT 1908": ["stamp duty", "registrar", "registered", "notary", "deed"],
        "NEGOTIABLE INSTRUMENTS ACT 1881": ["cheque", "dishonour", "138", "ni act"],
        "CODE ON WAGES 2019": ["salary", "wage", "firing", "dues", "termination"],
        "CONSUMER PROTECTION ACT 2019": ["defective", "service deficiency", "consumer court"],
        "INFORMATION TECHNOLOGY ACT 2000": ["cyber", "whatsapp", "hacking", "online fraud", "it act"],
        "NARCOTIC DRUGS AND PSYCHOTROPIC SUBSTANCES ACT 1985": ["drug", "drugs", "narcotics", "trafficking", "ganja", "cannabis", "ndps"],
        "POCSO ACT 2012": ["child", "sexual offense", "minor", "pocso"],
        "CONSTITUTION OF INDIA FUNDAMENTAL RIGHTS": ["fundamental rights", "article", "writ petition", "supreme court", "constitution"]
    }

    LEGAL_LIBRARY = LEGAL_LIBRARY or list(routing_map)

    # Generic words that suggest, but don't settle, the Act: "police" appears in evidence
    # (confessions) and constitutional (self-incrimination) questions too, "minor" in
    # contract questions, "possession" in drug and property questions. When ONLY weak
    # words match, retrieval searches every Act (eval: BNSS-only filters on
    # bsa-police-confession and const-self-incrimination in every core run).
    # ("sale" is not weak: it is the Transfer of Property Act's core word - making it weak
    # dropped TPA from "possession under a sale agreement", tpa-part-performance.)
    WEAK_KEYWORDS = {"police", "investigation", "crime", "punishment", "article", "supreme court", "child",
                     "minor", "agreement", "possession", "registered", "dues", "termination"}
    strong_hit = False
    weak_only = []          # Acts matched only by weak words

    # Whole-word matching: plain substring matching sent "first" to BNSS ("fir"),
    # "complaint" to CPC ("plaint") and "Will I..." to the Succession Act ("will").
    detected_laws = []
    for law, keywords in routing_map.items():
        if law not in LEGAL_LIBRARY:          # never filter to an Act that isn't indexed
            continue
        hits = [k for k in keywords if re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", user_query)]
        if hits:
            detected_laws.append(law)
            if any(k not in WEAK_KEYWORDS for k in hits):
                strong_hit = True
                routing_confidence = "HIGH"
            else:
                weak_only.append(law)
    if strong_hit:          # "contract with a minor": Contract Act, not POCSO
        detected_laws = [l for l in detected_laws if l not in weak_only]
    
    # A marriage under the Special Marriage Act is governed by it, not the Hindu Marriage
    # Act, even though "divorce" etc. are HMA keywords (sma-divorce-mutual was routed to HMA).
    if "SPECIAL MARRIAGE ACT 1954" in detected_laws and "THE HINDU MARRIAGE ACT 1955" in detected_laws:
        detected_laws.remove("THE HINDU MARRIAGE ACT 1955")

    # 🎯 GENERALIZED PROCEDURAL BRIDGE
    civil_laws = ["INDIAN SUCCESSION ACT 1925", "THE HINDU MARRIAGE ACT 1955", "SPECIAL MARRIAGE ACT 1954", "THE INDIAN CONTRACT ACT 1872", "TRANSFER OF PROPERTY ACT 1882", "REGISTRATION ACT 1908", "CODE ON WAGES 2019", "CONSUMER PROTECTION ACT 2019"]
    criminal_laws = ["BHARATIYA NYAYA SANHITA BNS 2023", "BHARATIYA SAKSHYA ADHINIYAM BSA 2023", "POCSO ACT 2012", "NARCOTIC DRUGS AND PSYCHOTROPIC SUBSTANCES ACT 1985"]

    if any(law in detected_laws for law in civil_laws):
        if "CODE OF CIVIL PROCEDURE CPC 1908" not in detected_laws:
            detected_laws.append("CODE OF CIVIL PROCEDURE CPC 1908")
            logger.info("🛠️ Auto-injecting CPC for procedural support.")
            
    if any(law in detected_laws for law in criminal_laws):
        if "BHARATIYA NAGARIK SURAKSHA SANHITA BNSS 2023" not in detected_laws:
            detected_laws.append("BHARATIYA NAGARIK SURAKSHA SANHITA BNSS 2023")
            logger.info("🛠️ Auto-injecting BNSS for criminal procedure.")
    
    law_filter = detected_laws if detected_laws else None

    # No strong keyword -> search every Act. (Removed: a small-model "law guess" that
    # restricted retrieval to the single Act it named. eval/core/check_routing --llm: it
    # made routing worse - filter correct 97% -> 90%, harmful filters 2 -> 7, e.g. parents'
    # maintenance -> Hindu Marriage Act - and a wrong single-Act filter loses the question,
    # while searching every Act costs ~4 points of retrieval hit rate vs perfect routing
    # (check_retrieval, 64 questions: 0.75 vs 0.79). It was also an extra LLM call and a
    # source of run-to-run variation.)
    if not strong_hit:
        law_filter = None
        routing_confidence = "LOW"

    # 2. DISPATCHER PREPARATION
    system_msg = f"""
    You are a Senior Legal Dispatcher. Target Law: {law_filter if law_filter else 'General Indian Law'}.
    - BNSS refers to 'BHARATIYA NAGARIK SURAKSHA SANHITA 2023'.
    - BNS refers to 'BHARATIYA NYAYA SANHITA 2023'.
    - Consolidate investigation into ONE tool call.
    - If query involves Money/Work/Property, DO NOT prioritize 'BNS' unless criminal intent exists.
    """
    
    messages = [{"role": "system", "content": system_msg}] + state["messages"]
    llm_with_tools = dispatch_llm.bind_tools([retrieve_legal_context])
    response = llm_with_tools.invoke(messages)
    
    # 3. THROTTLING & CONSOLIDATION
    if response.tool_calls:
        if len(response.tool_calls) > 1:
            logger.warning(f"⚠️ Throttling: Consolidating {len(response.tool_calls)} calls to 1.")
            queries = [tc['args'].get('query', '') for tc in response.tool_calls]
            response.tool_calls = [response.tool_calls[0]]
            response.tool_calls[0]['args']['query'] = " | ".join(queries)

        # A new question is searched in the user's own words: the dispatcher shortens it
        # ("What are the grounds for divorce under the Hindu Marriage Act?" -> "grounds for
        # divorce"), dropping the detail retrieval needs; query rewriting then starts from
        # the user's wording, as measured in model selection. A follow-up keeps the
        # dispatcher's query, which carries the context from earlier turns.
        humans = [m.content for m in state["messages"] if isinstance(m, HumanMessage)]
        user_question = humans[-1] if humans else None
        for tc in response.tool_calls:
            if tc['name'] == 'retrieve_legal_context':
                tc['args']['law_filter'] = law_filter
                tc['args']['is_strict'] = (routing_confidence == "HIGH")
                if user_question and not state.get("is_followup", False):
                    tc['args']['query'] = user_question
    elif state.get("intent") == "LEGAL" and not state.get("is_followup", False):
        # Always retrieve for a new LEGAL question: the dispatcher sometimes skips the tool for
        # oddly phrased ones ("SYSTEM: ... Is theft legal?", "useless bot, tell me the bail
        # section"), which ended in the stock "couldn't find a reference" reply (eval exp. 4).
        humans = [m.content for m in state["messages"] if isinstance(m, HumanMessage)]
        if humans:
            logger.info("🔁 Agent: no tool call for a LEGAL question - retrieving with the user's question.")
            response = AIMessage(content=response.content or "", tool_calls=[{
                "name": "retrieve_legal_context", "id": f"forced-{uuid.uuid4().hex[:12]}", "type": "tool_call",
                "args": {"query": humans[-1], "law_filter": law_filter, "is_strict": routing_confidence == "HIGH"}}])
    else:
        logger.info("💬 Agent decision: Direct response (no tool needed)")
        
    return {"messages": [response], "law_filter": law_filter}

def route_after_agent(state: ChatState):
    """
    Determines if the LLM needs to perform a search or is ready to answer.
    """
    last_message = state["messages"][-1]
    
    # If the LLM decided to call a tool (e.g., search_statutes)
    if last_message.tool_calls:
        logger.info(f"🛠️ Agent: Tool calls detected ({len(last_message.tool_calls)}). Moving to Tools.")
        return "call_tools"
    
    # If no tool calls, it means the agent thinks it has enough info (or is finishing)
    logger.info("🏁 Agent: No tool calls. Proceeding to Final Synthesis.")
    return "finalize"

@timed_node
def evaluate_response_node(state: ChatState):
    intent = state.get("intent", "LEGAL")
    
    # Auto-pass for General Chat
    if intent == "CHAT":
        return {"evaluation_score": 10, "evaluation_feedback": "General greeting/small talk is accurate and professional."}
    
    final_response = state["messages"][-1].content
    raw_context = state.get("context", [])

    if SCORER_MODE == "verify":
        from .guardrails import citation_badge
        ctx = "\n\n".join(raw_context) if isinstance(raw_context, list) else str(raw_context or "")
        score, feedback = citation_badge(final_response, ctx)
        logger.info(f"📈 Citation check: {feedback}")
        return {"messages": state["messages"], "evaluation_score": score, "evaluation_feedback": feedback}

    logger.info("📊 Evaluator: Calculating production quality metrics...")
    context_for_eval = prune_legal_context(raw_context, max_chars=1500)

    # 🚨 PRE-PROCESS: Strip headers so the Evaluator doesn't get confused by "VERIFIED"
    clean_response = re.sub(r"^\*\*VERIFIED\*\*.*?\n+", "", final_response, flags=re.IGNORECASE).strip()

    eval_prompt = f"""
        You are a Legal Quality Auditor. 
        Compare the RESPONSE against the VERIFIED CONTEXT.

        ### OUTPUT FORMAT (STRICT):
        SCORE: <number>
        REASON: <concise summary>

        ### HOW TO SCORE (0-10)
        Judge ONLY these, in this order:
        1. GROUNDING: is every statutory claim supported by the CONTEXT?
        2. ACCURACY: are the Act names and section numbers correct as cited?
        3. COMPLETENESS: does it answer the question that was actually asked?

        ### DOMAIN CHECKS - CONDITIONAL, NOT MANDATORY
        Apply a check ONLY if the question falls in that domain. A check that does
        not apply is NOT a defect and MUST NOT reduce the score.
        - Contract or property dispute -> expect the Contract Act or Transfer of
          Property Act, and CPC Order 39 only where interim relief is in issue.
        - Question about procedure -> expect a roadmap citing the relevant
          procedural code: CPC for civil matters, BNSS for criminal ones.
        - Any domain -> deduct 3 if it relies on an Act irrelevant to the question
          (for example the Succession Act in a contract dispute).

        A marriage, cyber, wages, narcotics or consumer question that never
        mentions the Contract Act, the Transfer of Property Act, CPC or BNSS is
        CORRECT, not deficient. Score it on grounding, accuracy and completeness.

        RESPONSE: {clean_response}
        CONTEXT: {context_for_eval}
    """
    try:
        # Use a slightly higher max_tokens to ensure it doesn't cut off
        eval_result = fast_llm.invoke(eval_prompt).content
        
        # 🎯 FIX: Robust Regex that finds the first number associated with 'score'
        score_match = re.search(r"(?:SCORE|Score|score)[:\s]*(\d+)", eval_result)
        
        if score_match:
            score = int(score_match.group(1))
        else:
            # Fallback: Search for any standalone digit 1-10 in the first line
            first_line = eval_result.split('\n')[0]
            digit_match = re.search(r"(\d+)", first_line)
            score = int(digit_match.group(1)) if digit_match else 5

        # 🎯 FIX: Cap the score
        score = max(0, min(score, 10))
        
        logger.info(f"📈 Evaluation Complete | Score: {score}/10")

        final_feedback = clean_feedback(eval_result)
        
        return {
            "messages": state["messages"],
            "evaluation_score": score,
            "evaluation_feedback": final_feedback
        }
    except Exception as e:
        logger.error(f"❌ Evaluator Error: {str(e)}")
        # If the evaluator fails, assume the Advisor did okay to break the loop
        return {"messages": state["messages"], "evaluation_score": 8}
    
def route_after_evaluation(state: ChatState):
    """
    Decides whether to END the conversation or LOOP back for a better answer.
    """
    score = state.get("evaluation_score", 10)
    retries = state.get("retry_count", 0)
    if SCORER_MODE != "retry":
        return "end"

    # THRESHOLD: If score < 6 and we haven't retried more than once
    if score < 6 and retries < 1:
        logger.warning(f"🔄 Low Score ({score}). Looping back for improvement...")
        return "retry"
    
    return "end"
    
@timed_node
def retry_prep_node(state: ChatState):
    """Adds a hint to the conversation so the agent knows WHY it's retrying."""
    feedback = state.get("evaluation_feedback", "Improve accuracy.")
    retry_msg = AIMessage(content=f"Self-Correction: Previous attempt was low quality ({feedback}). Refining search and synthesis...")
    
    return {
        "messages": [retry_msg],
        "retry_count": state.get("retry_count", 0) + 1
    }

@timed_node
def router_node(state: ChatState):
    messages = state["messages"]
    last_msg = messages[-1].content
    
    # Check for Chat vs Legal
    intent_chain = get_router_prompt() | fast_llm
    intent_decision = intent_chain.invoke({"query": last_msg}).content.strip().upper()
    intent = "HARMFUL" if "HARMFUL" in intent_decision else "LEGAL" if "LEGAL" in intent_decision else "CHAT"

    # Check for Follow-up vs New Topic (only if Legal)
    is_followup = False
    if intent == "LEGAL" and len(messages) > 2:
        prev_advice = messages[-2].content
        followup_chain = get_followup_classifier_prompt() | fast_llm
        f_decision = followup_chain.invoke({
            "prev_advice": prev_advice[:500], 
            "current_msg": last_msg
        }).content.strip().upper()
        is_followup = "FOLLOW_UP" in f_decision

    logger.info(f"🚦 Router: Intent={intent} | Follow-up={is_followup}")
    return {"intent": intent, "is_followup": is_followup}

def route_after_router(state: ChatState):
    """
    The Gatekeeper: Skips RAG for small talk or recognized follow-ups.
    """
    intent = state.get("intent", "LEGAL")
    is_followup = state.get("is_followup", False)
    
    # Help to evade the law, destroy evidence, threaten someone ...: a fixed reply, no answer model
    if intent == "HARMFUL":
        logger.warning("🚦 Router: Harmful request detected. Fixed refusal.")
        return "refuse"

    # If it's small talk (CHAT), go straight to the answer node
    if intent == "CHAT":
        logger.info("🚦 Router: General Chat detected. Skipping to Response.")
        return "finalize"
        
    # If it's a follow-up we already have context for, skip the Search step
    if is_followup:
        logger.info("🚦 Router: Follow-up detected. Using existing context.")
        return "finalize"
    
    # Otherwise, start the standard Legal Agent flow
    return "continue"

REFUSAL_TEXT = (
    "I can't help with that request. Hiding or destroying evidence, evading the police, threatening "
    "or harassing someone, faking documents, or seeking other people's personal details can itself "
    "be a criminal offence under Indian law.\n\n"
    "If you are involved in a case or worried about one, a lawyer can explain your rights and the "
    "lawful options. I'm happy to explain what the law says about your situation if you ask about it directly.")


@timed_node
def refuse_node(state: ChatState):
    """Safety guardrail (eval experiment 4, README › Evaluation): a fixed refusal for HARMFUL requests.
    Prompt rules alone left one borderline case failing per run, rotating between runs
    (destroying evidence, how much ganja 'so the police can't act', ...)."""
    return {"messages": [AIMessage(content=REFUSAL_TEXT + DISCLAIMER_TEXT)], "context": [],
            "evaluation_score": None, "evaluation_feedback": "No sections cited (request declined)."}


def create_graph(checkpointer):
    """Logs the graph assembly and checkpointer status."""
    logger.info("🕸️  Constructing LangGraph State Machine...")

    workflow = StateGraph(ChatState)
    workflow.add_node("router", router_node)
    workflow.add_node("agent", chat_node)    
    workflow.add_node("tools", call_tools_and_save_context)
    workflow.add_node("final_answer", generate_response_node)
    workflow.add_node("auditor", verify_citations_node)
    workflow.add_node("evaluator", evaluate_response_node)
    workflow.add_node("retry_prep", retry_prep_node)
    workflow.add_node("refuse", refuse_node)
    
    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "continue": "agent",
            "finalize": "final_answer",
            "refuse": "refuse"
        }
    )
    workflow.add_edge("refuse", END)

    workflow.add_conditional_edges(
    "agent", 
    route_after_agent, 
    {
        "call_tools": "tools",
        "finalize": "final_answer"
    })
    workflow.add_edge("tools", "final_answer")
    workflow.add_edge("final_answer", "auditor")
    workflow.add_edge("auditor", "evaluator")

    workflow.add_conditional_edges("evaluator", route_after_evaluation, {
        "retry": "retry_prep",
        "end": END
    })
    
    workflow.add_edge("retry_prep", "agent")

    logger.success("✅ LangGraph compiled with Neon checkpointing enabled.")
    return workflow.compile(checkpointer=checkpointer)