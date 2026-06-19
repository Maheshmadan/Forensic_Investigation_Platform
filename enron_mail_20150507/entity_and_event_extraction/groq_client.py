"""
Shared LLM client: Groq primary, local Ollama fallback (spec Part 9).
"""

import logging
import os
import time

from .pipeline_helpers import GROQ_MODEL, GROQ_REQUEST_DELAY_SEC

log = logging.getLogger("ediscovery.nlp.llm")

try:
    from groq import Groq
except ImportError:
    Groq = None

_RATE_LIMIT_HINTS = (
    "rate limit",
    "rate_limit",
    "429",
    "too many requests",
    "quota",
    "insufficient_quota",
    "request too large",
    "tokens per",
    "capacity",
    "overloaded",
)


def detect_llm_device():
    """Return 'cuda' if a GPU is visible to torch, else 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _is_rate_limited(exc):
    msg = str(exc).lower()
    for hint in _RATE_LIMIT_HINTS:
        if hint in msg:
            return True
    return False


class GroqClient:
    """Groq-first LLM client with automatic local Ollama fallback."""

    def __init__(self):
        self.client = None
        self.model = os.getenv("GROQ_MODEL", GROQ_MODEL)
        self.delay = float(os.getenv("GROQ_REQUEST_DELAY_SEC", str(GROQ_REQUEST_DELAY_SEC)))
        self._call_count = 0
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if Groq and api_key:
            try:
                self.client = Groq(api_key=api_key)
                log.info("Groq ready: model=%s delay=%.1fs", self.model, self.delay)
            except Exception as exc:
                log.warning("Groq init failed (%s) - will use Ollama fallback", exc)
        else:
            log.warning("Groq unavailable (missing package or GROQ_API_KEY) - using Ollama fallback")

        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        self.device = detect_llm_device()
        self._ollama = None
        self._ollama_ready = None
        self.last_backend = None
        if os.getenv("DISABLE_OLLAMA", "0").strip() == "1":
            self._ollama_ready = False

    @property
    def available(self):
        """True if either Groq or the Ollama fallback can serve a request."""
        if self.client is not None:
            return True
        return self._ensure_ollama()

    def _ensure_ollama(self):
        """Lazily connect to Ollama (and pull the model if needed). Cached."""
        if self._ollama_ready is not None:
            return self._ollama_ready
        try:
            import ollama
        except ImportError:
            log.warning("Ollama fallback unavailable: `pip install ollama` and run `ollama serve`")
            self._ollama_ready = False
            return False
        try:
            client = ollama.Client(host=self.ollama_host)
            names = set()
            try:
                model_list = client.list().get("models", [])
                for item in model_list:
                    name = item.get("model")
                    if not name:
                        name = item.get("name")
                    if name:
                        names.add(name)
            except Exception:
                names = set()

            present = False
            if self.ollama_model in names:
                present = True
            else:
                for name in names:
                    if str(name).startswith(self.ollama_model):
                        present = True
                        break

            if not present and os.getenv("OLLAMA_AUTO_PULL", "1").strip() == "1":
                log.info("Pulling Ollama model %s ...", self.ollama_model)
                client.pull(self.ollama_model)
            self._ollama = client
            self._ollama_ready = True
            log.info(
                "Ollama fallback ready: model=%s host=%s device=%s",
                self.ollama_model,
                self.ollama_host,
                self.device,
            )
        except Exception as exc:
            log.warning("Ollama fallback unavailable (%s)", exc)
            self._ollama_ready = False
        return self._ollama_ready

    @property
    def active_model(self):
        """Model id of whichever backend last answered (for note metadata)."""
        if self.last_backend == "ollama":
            return "ollama:" + self.ollama_model
        return self.model

    def chat(self, prompt, max_tokens=220, temperature=0.1):
        """Return model text. Tries Groq first, then Ollama on failure/rate limit."""
        self._call_count += 1

        if self.client is not None:
            text, rate_limited = self._chat_groq(prompt, max_tokens, temperature)
            if text is not None:
                self.last_backend = "groq"
                return text
            if rate_limited:
                log.warning("Groq rate-limited/exhausted - falling back to Ollama (%s)", self.ollama_model)
            else:
                log.warning("Groq failed - falling back to Ollama (%s)", self.ollama_model)

        if self._ensure_ollama():
            text = self._chat_ollama(prompt, max_tokens, temperature)
            if text is not None:
                self.last_backend = "ollama"
                return text

        return None

    def _chat_groq(self, prompt, max_tokens, temperature):
        """Return (text, rate_limited). text is None on failure."""
        retries = int(os.getenv("GROQ_MAX_RETRIES", "2"))
        backoff = self.delay
        for attempt in range(1, retries + 1):
            try:
                response = self.client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=self.model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = (response.choices[0].message.content or "").strip()
                time.sleep(self.delay)
                return text, False
            except Exception as exc:
                rate_limited = _is_rate_limited(exc)
                if rate_limited:
                    log.warning("Groq rate limit (attempt %d): %s", attempt, exc)
                    return None, True
                if attempt < retries:
                    log.warning("Groq attempt %d failed: %s - retry in %.1fs", attempt, exc, backoff / 2)
                    time.sleep(backoff / 2)
                    backoff = backoff * 2
                else:
                    log.error("Groq failed after %d attempts: %s", retries, exc)
                    return None, False
        return None, False

    def _chat_ollama(self, prompt, max_tokens, temperature):
        try:
            resp = self._ollama.chat(
                model=self.ollama_model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": temperature, "num_predict": max_tokens},
            )
            content = ""
            if isinstance(resp, dict):
                message = resp.get("message", {}) or {}
                content = message.get("content", "")
            else:
                message = getattr(resp, "message", None)
                if message:
                    content = getattr(message, "content", "") or ""
            return content.strip()
        except Exception as exc:
            log.error("Ollama chat failed: %s", exc)
            return None
