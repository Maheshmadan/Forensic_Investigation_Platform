from __future__ import annotations

import logging
import os
import time
from typing import Any

try:
    from .labels import VALID_LABELS, parse_label
except ImportError:
    from labels import VALID_LABELS, parse_label

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a forensic e-discovery triage agent.

Your job is to read one email and decide its triage label for an investigation.

Allowed labels (use submit_triage_label with exactly one):
- Relevant - clearly relates to the investigation context (Enron misconduct, internal operations, key people, evidence).
- Irrelevant - routine market commentary, external solicitations, or correspondence unrelated to the investigation.
- Needs Review - might relate to alleged misconduct but ambiguous or insufficient context.

Rules:
1. You MUST call submit_triage_label once with your final label and a short rationale.
2. Do not invent facts not supported by the email text.
3. Prefer Irrelevant when content is generic financial news or third-party marketing unrelated to Enron internal affairs.

Investigation context:
{investigation_context}
"""


def _build_user_message(message_id: str, body: str, keyword_score: float | None) -> str:
    trimmed = (body or "")[:6000]
    ks = keyword_score if keyword_score is not None else 0.0
    return (
        f"Message ID: {message_id}\n"
        f"Keyword score (0-1, from prior keyword scan): {ks:.3f}\n\n"
        f"Email body:\n---\n{trimmed}\n---\n\n"
        "Decide the triage label and call submit_triage_label."
    )


def _label_from_messages(messages: list[Any]) -> str:
    from langchain_core.messages import ToolMessage

    for msg in reversed(messages or []):
        if isinstance(msg, ToolMessage) and getattr(msg, "name", None) == "submit_triage_label":
            parsed = parse_label(str(msg.content))
            if parsed in VALID_LABELS:
                return parsed
    return "Needs Review"


def _label_from_executor_result(result: dict[str, Any]) -> str:
    if "messages" in result:
        return _label_from_messages(result.get("messages") or [])
    for action, observation in result.get("intermediate_steps") or []:
        tool_name = getattr(action, "tool", None) or ""
        if tool_name != "submit_triage_label":
            continue
        if isinstance(observation, str) and observation.strip():
            parsed = parse_label(observation)
            if parsed in VALID_LABELS:
                return parsed
        tool_input = getattr(action, "tool_input", None)
        if isinstance(tool_input, dict):
            parsed = parse_label(str(tool_input.get("label", "")))
            if parsed in VALID_LABELS:
                return parsed
        if isinstance(tool_input, str):
            parsed = parse_label(tool_input)
            if parsed in VALID_LABELS:
                return parsed
    return parse_label(str(result.get("output") or ""))


class TriageRelevancyAgent:
    """LangChain tool-calling agent backed by Groq."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.api_key = (
            os.getenv("GROQ_API_KEY", "").strip()
            or str(cfg.get("groq_api_key") or "").strip()
        )
        self.model = os.getenv("GROQ_MODEL", cfg.get("groq_model", "llama-3.1-8b-instant"))
        self.delay = float(
            os.getenv("GROQ_REQUEST_DELAY_SEC", cfg.get("groq_request_delay_sec", 2.0))
        )
        self.max_iterations = int(cfg.get("relevancy_agent_max_iterations", 4))
        self.investigation_context = str(cfg.get("investigation_context", ""))
        self._runner: Any = None
        self._backend: str | None = None
        self._available: bool | None = None

    @property
    def available(self) -> bool:
        if self._available is None:
            self._available = self._try_build() is not None
        return self._available

    def _make_submit_tool(self):
        from langchain_core.tools import tool

        @tool
        def submit_triage_label(label: str, rationale: str = "") -> str:
            """Record the final triage label for the email under review.

            Args:
                label: Exactly one of Relevant, Irrelevant, Needs Review.
                rationale: One or two sentences explaining the decision.
            """
            normalized = parse_label(label)
            log.debug("Agent label=%s rationale=%s", normalized, (rationale or "")[:120])
            return normalized

        return submit_triage_label

    def _make_llm(self):
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=self.model,
            api_key=self.api_key,
            temperature=float(self.cfg.get("llm_temperature", 0.1)),
            max_tokens=int(self.cfg.get("llm_max_tokens", 256)),
        )

    def _try_build_modern(self, llm: Any, submit_tool: Any) -> Any | None:
        try:
            from langchain.agents import create_agent
            from langchain_core.messages import HumanMessage
        except ImportError:
            return None

        system = SYSTEM_PROMPT.format(
            investigation_context=self.investigation_context.strip()
        )
        graph = create_agent(llm, tools=[submit_tool], system_prompt=system)
        recursion_limit = max(4, self.max_iterations * 2)

        class _ModernRunner:
            def invoke(self, *, user_input: str) -> dict[str, Any]:
                return graph.invoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config={"recursion_limit": recursion_limit},
                )

        self._backend = "langgraph"
        self._runner = _ModernRunner()
        log.info("LangChain triage agent ready (langgraph): model=%s", self.model)
        return self._runner

    def _try_build_classic(self, llm: Any, submit_tool: Any) -> Any | None:
        try:
            from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
            from langchain_core.prompts import ChatPromptTemplate
        except ImportError:
            return None

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ]
        )
        agent = create_tool_calling_agent(llm, [submit_tool], prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=[submit_tool],
            verbose=False,
            max_iterations=self.max_iterations,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

        ctx = self.investigation_context.strip()

        class _ClassicRunner:
            def __init__(self, ex: AgentExecutor, investigation_context: str):
                self._ex = ex
                self._ctx = investigation_context

            def invoke(self, *, user_input: str) -> dict[str, Any]:
                return self._ex.invoke(
                    {"input": user_input, "investigation_context": self._ctx}
                )

        self._backend = "classic"
        self._runner = _ClassicRunner(executor, ctx)
        log.info("LangChain triage agent ready (classic): model=%s", self.model)
        return self._runner

    def _try_build(self) -> Any | None:
        if not self.api_key:
            log.warning("GROQ_API_KEY not set; LangChain triage agent unavailable")
            return None
        try:
            from langchain_groq import ChatGroq  # noqa: F401
        except ImportError as exc:
            log.warning(
                "langchain-groq not installed (%s). pip install langchain-groq",
                exc,
            )
            return None

        submit_tool = self._make_submit_tool()
        llm = self._make_llm()
        runner = self._try_build_modern(llm, submit_tool) or self._try_build_classic(
            llm, submit_tool
        )
        if runner is None:
            log.warning(
                "LangChain agent API unavailable. pip install langchain langchain-groq"
            )
        return runner

    def classify_sync(
        self,
        message_id: str,
        body: str,
        investigation_context: str,
        *,
        keyword_score: float | None = None,
    ) -> str:
        if investigation_context.strip():
            self.investigation_context = investigation_context.strip()

        if self._runner is None and self._try_build() is None:
            return "Needs Review"

        user_input = _build_user_message(message_id, body, keyword_score)
        try:
            result = self._runner.invoke(user_input=user_input)
            label = _label_from_executor_result(result)
            time.sleep(self.delay)
            return label
        except Exception as exc:
            log.warning("LangChain agent failed for %s: %s", message_id, exc)
            return "Needs Review"
