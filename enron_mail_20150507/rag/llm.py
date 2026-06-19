# LLM answer generation from retrieved evidence only.
# Optional: Ollama (local) or Groq API. Falls back to None -> retriever uses chunk summary.

import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from observability.tracker import get_tracker  # noqa: E402

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

INSUFFICIENT = "Insufficient evidence found in retrieved messages to answer the question."


def format_citation(message_id, sender, sent_date):
    name = sender or "Unknown"
    d = str(sent_date)[:10] if sent_date else "unknown"
    mid = str(message_id or "")
    if not mid.upper().startswith("MSG"):
        mid = f"MSG{mid}"
    return f"[{mid}, {name}, {d}]"


def build_context(chunks, max_chars=6000):
    parts = []
    total = 0
    for ch in chunks:
        text = (ch.get("chunk_text") or "")[:2000]
        if not text:
            continue
        block = (
            f"--- Chunk thread={ch.get('thread_id')} index={ch.get('chunk_index')} "
            f"score={ch.get('similarity_score', 0):.4f} ---\n{text}"
        )
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def build_citation_lines(evidence, limit=8):
    lines = []
    for ev in evidence[:limit]:
        lines.append(format_citation(ev.get("message_id"), ev.get("sender"), ev.get("sent_date")))
    return "\n".join(lines)


def _build_prompt(query, context, cites):
    return (
        "You are a forensic email investigator. Answer using ONLY the evidence below.\n"
        "Do not invent facts. Cite sources as [MSG####, Name, YYYY-MM-DD].\n"
        "If the question quotes facts from an email, explain what the evidence says about those facts "
        "(who, what company, volumes, dates, and reasons if stated).\n"
        "Use the highest-scoring chunk first. Ignore unrelated chunks.\n"
        f"Reply with {INSUFFICIENT!r} ONLY if none of the evidence is relevant to the question.\n\n"
        f"QUESTION: {query}\n\n"
        f"EVIDENCE:\n{context}\n\n"
        f"AVAILABLE CITATIONS:\n{cites}\n\n"
        "ANSWER:"
    )


def _call_ollama(prompt):
    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=120,
        )
        if r.status_code == 200:
            text = (r.json().get("response") or "").strip()
            if text:
                get_tracker().log_llm_usage(
                    model_name=OLLAMA_MODEL,
                    provider="ollama",
                    inference_time_sec=time.perf_counter() - t0,
                )
                return text
    except Exception:
        pass
    return None


def _call_groq(prompt):
    if not GROQ_API_KEY:
        return None
    t0 = time.perf_counter()
    try:
        r = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 800,
            },
            timeout=60,
        )
        if r.status_code == 200:
            data = r.json()
            text = (data["choices"][0]["message"]["content"] or "").strip()
            if text:
                usage = data.get("usage") or {}
                get_tracker().log_llm_usage(
                    model_name=GROQ_MODEL,
                    provider="groq",
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    inference_time_sec=time.perf_counter() - t0,
                )
                return text
    except Exception:
        pass
    return None


def generate_answer(query, chunks, evidence, mode=None):
    """
    mode: 'groq' | 'ollama' | None (try env RAG_LLM_MODE)
    Returns answer string or None if LLM unavailable.
    """
    if not evidence and not chunks:
        return INSUFFICIENT

    context = build_context(chunks)
    cites = build_citation_lines(evidence)
    if not context.strip():
        return INSUFFICIENT

    prompt = _build_prompt(query, context, cites)
    mode = (mode or os.getenv("RAG_LLM_MODE", "none")).lower()
    tracker = get_tracker()
    model_name = GROQ_MODEL if mode == "groq" else OLLAMA_MODEL
    provider = mode if mode in ("groq", "ollama") else "auto"

    with tracker.llm_call(model_name=model_name, provider=provider, params={"query_len": len(query)}):
        if mode == "groq":
            ans = _call_groq(prompt)
            if ans:
                return ans
        elif mode == "ollama":
            ans = _call_ollama(prompt)
            if ans:
                return ans
        else:
            ans = _call_ollama(prompt)
            if ans:
                return ans
            ans = _call_groq(prompt)
            if ans:
                return ans

    return None
