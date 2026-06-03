

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any

log = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"


class _TokenBucket:

    def __init__(self, rpm: int):
        self.rpm = int(rpm) if rpm and int(rpm) > 0 else 0
        self.interval = 60.0 / self.rpm if self.rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next = time.monotonic()

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next:
                to_wait = self._next - now
                time.sleep(to_wait)
                self._next += self.interval
            else:
                self._next = now + self.interval

try:
    from groq import Groq
except ImportError:
    Groq = None  # type: ignore[misc, assignment]


def _resolve_api_key(cfg: dict[str, Any]) -> str:
    return (
        os.getenv("GROQ_API_KEY", "").strip()
        or str(cfg.get("groq_api_key") or "").strip()
    )


class GroqClassifier:
    def __init__(self, cfg: dict[str, Any]):
        self.api_key = _resolve_api_key(cfg)
        self.model = os.getenv("GROQ_MODEL", cfg.get("groq_model", DEFAULT_GROQ_MODEL))
        self.delay = float(
            os.getenv(
                "GROQ_REQUEST_DELAY_SEC",
                cfg.get("groq_request_delay_sec", 2.0),
            )
        )
        self.max_tokens = int(cfg.get("llm_max_tokens", 120))
        self.temperature = float(cfg.get("llm_temperature", 0.1))
        self.timeout_sec = int(cfg.get("groq_timeout_sec", 60))
        self._available: bool | None = None
        self._client: Any = None
        max_rpm = int(os.getenv("GROQ_MAX_RPM", cfg.get("groq_max_rpm", 20)))
        self._throttle = _TokenBucket(max_rpm)

        if self.api_key and Groq is not None:
            self._client = Groq(api_key=self.api_key)

    def check_available(self) -> bool:
        if not self.api_key:
            log.warning(
                "GROQ_API_KEY is not set; Groq classifier unavailable. "
                "Add GROQ_API_KEY to the project .env file."
            )
            self._available = False
            return False

        if self._client is not None:
            try:
                models = self._client.models.list()
                model_ids = {m.id for m in models.data}
                if self.model in model_ids:
                    self._available = True
                    log.info("Groq ready: model=%s delay=%.1fs", self.model, self.delay)
                    return True
                log.warning(
                    "Groq API reachable but model '%s' not found. "
                    "Available (sample): %s",
                    self.model,
                    sorted(model_ids)[:8],
                )
                self._available = False
                return False
            except Exception as exc:
                self._log_auth_failure(exc)
                self._available = False
                return False

        return self._check_available_urllib()

    def _log_auth_failure(self, exc: Exception) -> None:
        msg = str(exc).lower()
        if "403" in msg or "forbidden" in msg:
            log.warning(
                "Groq API rejected the key (403 Forbidden). "
                "Check GROQ_API_KEY in .env — create or rotate at https://console.groq.com/keys"
            )
        elif "401" in msg or "invalid" in msg and "api" in msg:
            log.warning(
                "Groq API key invalid (401). Set a valid GROQ_API_KEY in .env"
            )
        else:
            log.warning("Groq API not reachable: %s", exc)

    def _check_available_urllib(self) -> bool:
        req = urllib.request.Request(
            GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            model_ids = {m.get("id", "") for m in data.get("data", [])}
            if self.model in model_ids:
                self._available = True
                log.info("Groq ready (urllib): model=%s", self.model)
                return True
            log.warning(
                "Groq model '%s' not found. Available: %s",
                self.model,
                sorted(model_ids)[:8],
            )
            self._available = False
            return False
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                err = exc.read().decode("utf-8", errors="replace")
                log.warning("Groq HTTP %s: %s", exc.code, err[:200])
                log.warning(
                    "Set a valid GROQ_API_KEY in .env (https://console.groq.com/keys)"
                )
            else:
                log.warning("Groq API not reachable: HTTP %s", exc.code)
            self._available = False
            return False
        except Exception as exc:
            log.warning("Groq API not reachable: %s", exc)
            self._available = False
            return False

    @property
    def available(self) -> bool:
        if self._available is None:
            return self.check_available()
        return self._available

    def classify_sync(self, prompt: str) -> str | None:
        if not self.api_key:
            return None
        if self._client is not None:
            return self._classify_sdk(prompt)
        return self._classify_urllib(prompt)

    def _classify_sdk(self, prompt: str) -> str | None:
        retries = int(os.getenv("GROQ_MAX_RETRIES", "3"))
        backoff = self.delay
        for attempt in range(1, retries + 1):
            try:
                self._throttle.wait()
            except Exception:
                pass
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                text = (response.choices[0].message.content or "").strip()
                time.sleep(self.delay)
                return text
            except Exception as exc:
                msg = str(exc)
                is_rate = "429" in msg or "rate" in msg.lower()
                log.warning("Groq attempt %d/%d failed: %s", attempt, retries, exc)
                if attempt < retries:
                    suggested = None
                    m = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)s", msg, re.I)
                    if m:
                        try:
                            suggested = float(m.group(1))
                        except Exception:
                            suggested = None

                    if is_rate:
                        wait = max(backoff * 2, 5.0)
                        if suggested:
                            wait = max(wait, suggested)
                        wait *= 1 + (random.random() * 0.2 - 0.1)
                        try:
                            self.delay = min(self.delay * 2, 60.0)
                        except Exception:
                            pass
                    else:
                        wait = backoff * (1 + random.random() * 0.1)

                    time.sleep(wait)
                    backoff *= 2
                else:
                    return None
        return None

    def _classify_urllib(self, prompt: str) -> str | None:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            GROQ_API_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        retries = int(os.getenv("GROQ_MAX_RETRIES", "3"))
        backoff = self.delay
        for attempt in range(1, retries + 1):
            try:
                self._throttle.wait()
            except Exception:
                pass
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = (
                    (data.get("choices") or [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    or ""
                )
                time.sleep(self.delay)
                return text.strip()
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                log.warning(
                    "Groq HTTP %s on attempt %d/%d: %s",
                    exc.code,
                    attempt,
                    retries,
                    err_body[:200],
                )
                if exc.code in (401, 403):
                    return None
                suggested = None
                try:
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    if ra:
                        suggested = float(ra)
                except Exception:
                    suggested = None

                if suggested is None and err_body:
                    m = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)s", err_body, re.I)
                    if m:
                        try:
                            suggested = float(m.group(1))
                        except Exception:
                            suggested = None

                if exc.code == 429 and attempt < retries:
                    wait = max(backoff * 2, 5.0)
                    if suggested:
                        wait = max(wait, suggested)
                    wait *= 1 + (random.random() * 0.2 - 0.1)
                    try:
                        self.delay = min(self.delay * 2, 60.0)
                    except Exception:
                        pass
                    time.sleep(wait)
                    backoff *= 2
                elif attempt < retries:
                    time.sleep(backoff)
                    backoff *= 2
                else:
                    return None
            except Exception as exc:
                log.warning("Groq attempt %d/%d failed: %s", attempt, retries, exc)
                if attempt < retries:
                    time.sleep(backoff)
                    backoff *= 2
                else:
                    return None
        return None
