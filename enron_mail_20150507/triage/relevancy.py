import asyncio
import logging
import os
import time

from triage_db import db_cursor, ensure_triage_table, get_connection, load_config

log = logging.getLogger(__name__)
__all__ = ["VALID_LABELS", "parse_label", "run_relevancy", "run_llm_relevancy", "apply_keyword_labels"]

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


VALID_LABELS = {"Relevant", "Irrelevant", "Needs Review"}


def parse_label(text):
    if not text:
        return "Needs Review"
    t = text.strip()
    for label in VALID_LABELS:
        if label.lower() in t.lower():
            return label
    lower = t.lower()
    if "review" in lower:
        return "Needs Review"
    if "irrelevant" in lower:
        return "Irrelevant"
    if "relevant" in lower:
        return "Relevant"
    return "Needs Review"


def build_user_message(message_id, body, keyword_score):
    trimmed = (body or "")[:6000]
    if keyword_score is not None:
        ks = keyword_score
    else:
        ks = 0.0
    return (
        f"Message ID: {message_id}\n"
        f"Keyword score (0-1, from prior keyword scan): {ks:.3f}\n\n"
        f"Email body:\n---\n{trimmed}\n---\n\n"
        "Decide the triage label and call submit_triage_label."
    )


def label_from_messages(messages):
    from langchain_core.messages import ToolMessage

    if not messages:
        return "Needs Review"

    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            name = getattr(msg, "name", None)
            if name == "submit_triage_label":
                parsed = parse_label(str(msg.content))
                if parsed in VALID_LABELS:
                    return parsed
    return "Needs Review"


def label_from_executor_result(result):
    if "messages" in result:
        return label_from_messages(result.get("messages") or [])

    steps = result.get("intermediate_steps") or []
    for action, observation in steps:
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

    def __init__(self, cfg):
        self.cfg = cfg
        self.api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not self.api_key:
            self.api_key = str(cfg.get("groq_api_key") or "").strip()
        self.model = os.getenv("GROQ_MODEL", cfg.get("groq_model", "llama-3.1-8b-instant"))
        self.delay = float(
            os.getenv("GROQ_REQUEST_DELAY_SEC", cfg.get("groq_request_delay_sec", 2.0))
        )
        self.max_iterations = int(cfg.get("relevancy_agent_max_iterations", 4))
        self.investigation_context = str(cfg.get("investigation_context", ""))
        self._runner = None
        self._backend = None
        self._available = None

    def is_available(self):
        if self._available is None:
            result = self.try_build()
            if result is not None:
                self._available = True
            else:
                self._available = False
        return self._available

    def make_submit_tool(self):
        from langchain_core.tools import tool

        @tool
        def submit_triage_label(label, rationale=""):
            """Record the final triage label for the email under review."""
            normalized = parse_label(label)
            log.debug("Agent label=%s rationale=%s", normalized, (rationale or "")[:120])
            return normalized

        return submit_triage_label

    def make_llm(self):
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=self.model,
            api_key=self.api_key,
            temperature=float(self.cfg.get("llm_temperature", 0.1)),
            max_tokens=int(self.cfg.get("llm_max_tokens", 256)),
        )

    def try_build_modern(self, llm, submit_tool):
        try:
            from langchain.agents import create_agent
            from langchain_core.messages import HumanMessage
        except ImportError:
            return None

        system = SYSTEM_PROMPT.format(
            investigation_context=self.investigation_context.strip()
        )
        graph = create_agent(llm, tools=[submit_tool], system_prompt=system)
        recursion_limit = self.max_iterations * 2
        if recursion_limit < 4:
            recursion_limit = 4

        class ModernRunner:
            def __init__(self, graph_obj, limit):
                self.graph = graph_obj
                self.limit = limit

            def invoke(self, user_input=""):
                return self.graph.invoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config={"recursion_limit": self.limit},
                )

        self._backend = "langgraph"
        self._runner = ModernRunner(graph, recursion_limit)
        log.info("LangChain triage agent ready (langgraph): model=%s", self.model)
        return self._runner

    def try_build_classic(self, llm, submit_tool):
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

        class ClassicRunner:
            def __init__(self, ex, investigation_context):
                self._ex = ex
                self._ctx = investigation_context

            def invoke(self, user_input=""):
                return self._ex.invoke(
                    {"input": user_input, "investigation_context": self._ctx}
                )

        self._backend = "classic"
        self._runner = ClassicRunner(executor, ctx)
        log.info("LangChain triage agent ready (classic): model=%s", self.model)
        return self._runner

    def try_build(self):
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

        submit_tool = self.make_submit_tool()
        llm = self.make_llm()
        runner = self.try_build_modern(llm, submit_tool)
        if runner is None:
            runner = self.try_build_classic(llm, submit_tool)
        if runner is None:
            log.warning(
                "LangChain agent API unavailable. pip install langchain langchain-groq"
            )
        return runner

    def classify_sync(self, message_id, body, investigation_context, keyword_score=None):
        if investigation_context.strip():
            self.investigation_context = investigation_context.strip()

        if self._runner is None:
            if self.try_build() is None:
                return "Needs Review"

        user_input = build_user_message(message_id, body, keyword_score)
        try:
            result = self._runner.invoke(user_input=user_input)
            label = label_from_executor_result(result)
            time.sleep(self.delay)
            return label
        except Exception as exc:
            log.warning("LangChain agent failed for %s: %s", message_id, exc)
            return "Needs Review"


async def classify_one_message(agent, mid, body, investigation_context, keyword_score, sem):
    async with sem:
        loop = asyncio.get_running_loop()
        label = await loop.run_in_executor(
            None,
            lambda: agent.classify_sync(
                mid,
                body,
                investigation_context,
                keyword_score=keyword_score,
            ),
        )
        return mid, label


async def classify_batch_async(agent, items, investigation_context, batch_size):
    sem = asyncio.Semaphore(batch_size)
    tasks = []
    for mid, body, keyword_score in items:
        task = classify_one_message(
            agent, mid, body, investigation_context, keyword_score, sem
        )
        tasks.append(task)

    results = await asyncio.gather(*tasks, return_exceptions=True)

    out = []
    for i in range(len(items)):
        item = items[i]
        mid = item[0]
        res = results[i]
        if isinstance(res, Exception):
            log.warning("Relevancy classify failed for %s: %s", mid, res)
            out.append((mid, "Needs Review"))
        else:
            out.append(res)
    return out


def write_labels(conn, results):
    if not results:
        return
    update_rows = []
    for mid, label in results:
        update_rows.append((label, mid))
    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE triage SET triage_label = %s WHERE message_id = %s AND triage_label IS NULL",
            update_rows,
        )
    conn.commit()


def fetch_for_relevancy(conn, message_ids=None):
    sql = """
        SELECT message_id, effective_body, keyword_score, triage_label
        FROM triage
    """
    params = ()
    if message_ids:
        sql += " WHERE message_id = ANY(%s)"
        params = (message_ids,)
    with db_cursor(conn) as cur:
        cur.execute(sql, params)
        rows = []
        for r in cur.fetchall():
            rows.append(dict(r))
        return rows


def apply_keyword_labels(conn, cfg=None, message_ids=None, llm_all=False):
    if cfg is None:
        cfg = load_config()
    ensure_triage_table(conn)
    rows = fetch_for_relevancy(conn, message_ids)
    if not rows:
        return 0, []

    llm_min = float(cfg.get("keyword_llm_min_score", 0.3))
    prefilter = bool(cfg.get("keyword_prefilter_before_llm", True))
    if llm_all:
        prefilter = False

    irrelevant_updates = []
    low_keyword_updates = []
    llm_queue = []

    for r in rows:
        mid = r["message_id"]
        body = r.get("effective_body") or ""
        ks = float(r.get("keyword_score") or 0)

        if not prefilter:
            llm_queue.append((mid, body))
            continue

        if ks == 0.0:
            irrelevant_updates.append(("Irrelevant", mid))
        elif ks < llm_min:
            low_keyword_updates.append(("Irrelevant", mid))
        else:
            llm_queue.append((mid, body))

    if irrelevant_updates or low_keyword_updates:
        all_updates = irrelevant_updates + low_keyword_updates
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE triage SET triage_label = %s WHERE message_id = %s AND triage_label IS NULL",
                all_updates,
            )
        conn.commit()

    log.info(
        "Keyword pre-filter: %d Irrelevant (no keywords), %d Irrelevant (score < %.2f), %d queued for agent",
        len(irrelevant_updates),
        len(low_keyword_updates),
        llm_min,
        len(llm_queue),
    )
    return len(irrelevant_updates) + len(low_keyword_updates), llm_queue


def run_llm_relevancy(conn, llm_queue, cfg=None):
    if not llm_queue:
        return 0

    if cfg is None:
        cfg = load_config()
    investigation = cfg.get("investigation_context", "")
    batch_size = int(cfg.get("groq_batch_size", 2))
    commit_every = int(cfg.get("llm_commit_batch_size", 50))

    agent = TriageRelevancyAgent(cfg)
    if not agent.is_available():
        log.warning(
            "LangChain/Groq agent unavailable; marking %d messages as Needs Review. "
            "Set GROQ_API_KEY and install langchain-groq",
            len(llm_queue),
        )
        needs_review = []
        for mid, _ in llm_queue:
            needs_review.append((mid, "Needs Review"))
        write_labels(conn, needs_review)
        return len(llm_queue)

    mids = []
    for mid, _ in llm_queue:
        mids.append(mid)
    rows_by_mid = {}
    for r in fetch_for_relevancy(conn, mids):
        rows_by_mid[r["message_id"]] = r

    items = []
    for mid, body in llm_queue:
        row = rows_by_mid.get(mid, {})
        ks = row.get("keyword_score")
        if ks is not None:
            items.append((mid, body, float(ks)))
        else:
            items.append((mid, body, None))

    log.info("LangChain/Groq agent classifying %d messages (model=%s)", len(items), agent.model)

    total = len(items)
    done = 0
    start = 0
    while start < total:
        end = start + commit_every
        if end > total:
            end = total
        chunk = items[start:end]
        chunk_results = asyncio.run(
            classify_batch_async(agent, chunk, investigation, batch_size)
        )
        write_labels(conn, chunk_results)
        done += len(chunk_results)
        log.info("Relevancy labeled %d / %d messages", done, total)
        start = end

    return done


def run_relevancy(conn, cfg=None, message_ids=None, use_llm=True, llm_all=False):
    n_irrelevant, llm_queue = apply_keyword_labels(conn, cfg, message_ids, llm_all=llm_all)
    if not use_llm:
        if llm_queue:
            updates = []
            for mid, _ in llm_queue:
                updates.append(("Needs Review", mid))
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE triage SET triage_label = %s WHERE message_id = %s AND triage_label IS NULL",
                    updates,
                )
            conn.commit()
            log.info("LLM skipped: %d messages set to Needs Review", len(llm_queue))
        return n_irrelevant + len(llm_queue)
    return n_irrelevant + run_llm_relevancy(conn, llm_queue, cfg)
