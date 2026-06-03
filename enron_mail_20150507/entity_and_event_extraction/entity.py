
from __future__ import annotations

import hashlib
import html as html_module
import logging
import os
import re
import uuid
from typing import Any

import pandas as pd

log = logging.getLogger("ediscovery.nlp.entity")

# ---------------------------------------------------------------------------
# Environment config
# ---------------------------------------------------------------------------

GLINER_MODEL   = os.getenv("GLINER_MODEL",   "urchade/gliner_medium-v2.1")
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "6000"))
GLINER_THRESHOLD = float(os.getenv("GLINER_THRESHOLD", "0.5"))
ENTITY_CONFIDENCE_THRESHOLD = float(os.getenv("ENTITY_CONFIDENCE_THRESHOLD", "0.40"))

# Internal type -> output table type labels
TYPE_DISPLAY = {
    "PERSON": "Person",
    "ORG": "Organization",
    "LOCATION": "Location",
    "DATE": "DateTime",
    "MONEY": "Money",
    "PROJECT": "Project",
    "CONTRACT": "Contract",
    "VENDOR": "Vendor",
    "EMAIL": "Person",
    "REGULATION": "Regulation",
}

# ---------------------------------------------------------------------------
# Text preprocessing — strip HTML / URLs / headers BEFORE NER
# ---------------------------------------------------------------------------

_RE_HTML_TAG          = re.compile(r"<[^>]{1,500}>", re.DOTALL)
_RE_URL               = re.compile(r"https?://[^\s\])<>\"]{3,}", re.IGNORECASE)
_RE_IMAGE_PLACEHOLDER = re.compile(r"\[IMAGE\]", re.IGNORECASE)
_RE_EMAIL_HEADER_LINE = re.compile(
    r"^(Cc|Bcc|Subject|X-From|X-To|X-cc|X-bcc|X-Folder|X-Origin|"
    r"X-FileName|Mime-Version|Content-Type|Content-Transfer-Encoding|"
    r"Message-ID):\s*.*$",
    re.MULTILINE | re.IGNORECASE,
)
_RE_MULTI_SPACE   = re.compile(r"[ \t]+")
_RE_MULTI_NEWLINE = re.compile(r"\n{3,}")


def preprocess_text(text: Any) -> str:
    """Clean raw text before entity extraction.

    Strips HTML, URLs, [IMAGE] tokens, leaked email headers,
    and normalises whitespace. Returns empty string for NaN/None.
    """
    if text is None:
        return ""
    s = str(text)
    if s.lower().strip() in ("nan", "none", "null", ""):
        return ""

    s = _RE_HTML_TAG.sub(" ", s)
    s = html_module.unescape(s)
    s = _RE_URL.sub(" ", s)
    s = _RE_IMAGE_PLACEHOLDER.sub(" ", s)
    s = _RE_EMAIL_HEADER_LINE.sub("", s)
    s = _RE_MULTI_SPACE.sub(" ", s)
    s = _RE_MULTI_NEWLINE.sub("\n\n", s)
    return s.strip()


# ---------------------------------------------------------------------------
# GLiNER label → internal entity type mapping
# ---------------------------------------------------------------------------

GLINER_LABEL_MAP: dict[str, str] = {
    "person":             "PERSON",
    "organization":       "ORG",
    "company":            "ORG",
    "location":           "LOCATION",
    "city":               "LOCATION",
    "country":            "LOCATION",
    "geographic place":   "LOCATION",
    "date":               "DATE",
    "time":               "DATE",
    "money":              "MONEY",
    "dollar amount":      "MONEY",
    "project name":       "PROJECT",
    "contract name":      "CONTRACT",
    "vendor or supplier": "VENDOR",
}

# Plain-English descriptions passed to GLiNER.
# More specific descriptions → higher precision.
GLINER_LABELS: list[str] = [
    "person",
    "organization",        # real companies / institutions only
    "geographic place",    # cities, countries, regions — NOT tech terms
    "date",
    "money",
    "project name",
    "contract name",
    "vendor or supplier",
]

# ---------------------------------------------------------------------------
# Entity resolution helpers
# ---------------------------------------------------------------------------

NICKNAME_MAP: dict[str, str] = {
    "bob":     "robert",
    "bobby":   "robert",
    "rob":     "robert",
    "bill":    "william",
    "billy":   "william",
    "will":    "william",
    "jim":     "james",
    "jimmy":   "james",
    "mike":    "michael",
    "dave":    "david",
    "chris":   "christopher",
    "tom":     "thomas",
    "steve":   "steven",
    "liz":     "elizabeth",
    "beth":    "elizabeth",
    "kate":    "katherine",
    "kathy":   "katherine",
    "jen":     "jennifer",
    "joe":     "joseph",
    "sam":     "samuel",
}

ORG_SUFFIXES: list[str] = [
    "incorporated", "inc", "corp", "corporation", "llc", "l.l.c",
    "ltd", "limited", "co", "company", "group", "holdings",
    "partners", "plc",
]

US_STATE_ABBREVIATIONS: set[str] = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","IA","ID",
    "IL","IN","KS","KY","LA","MA","MD","ME","MI","MN","MO","MS","MT",
    "NC","ND","NE","NH","NJ","NM","NV","NY","OH","OK","OR","PA","RI",
    "SC","SD","TN","TX","UT","VA","VT","WA","WI","WV","WY",
}

# ---------------------------------------------------------------------------
# Quality filters
# ---------------------------------------------------------------------------

_STOPWORD_ENTITIES: set[str] = {
    "the","a","an","and","or","but","for","from","with","in","on","at",
    "to","of","by","is","it","as","if","so","no","not","all","we","he",
    "she","they","you","me","us","my","our","your","his","her","its",
    "who","what","how","when","where","why","which","be","am","are",
    "was","were","do","does","did","has","had","have","will","would",
    "could","should","may","might","can","now","new","top","get","see",
    "click","here","more","also","just","back","out","over","up","off",
    "down","still","even","well","then","than","very","too","much",
    "many","some","any","each","every","most","other","own","same",
    "such","only","few","both","after","before","between","through",
    "into","about","again","once","never","always","ahead",
    "re","fwd","fw","sent","received","date","subject","message",
    "dear","hi","hello","thanks","thank","regards","best","sincerely",
    "please","note","info","update","reply","forward",
}

_HTML_NOISE: set[str] = {
    "image","img","font","href","bgcolor","nbsp","table","tbody","tr",
    "td","th","div","span","br","style","class","align","valign",
    "border","cellpadding","cellspacing","width","height","color",
    "size","face","type","src","alt","title","sup","sub","bold",
    "italic","center","left","right","ffffff","rect","body","head","html",
}

_ENRON_INTERNAL_CODES: set[str] = {
    "ect","hou","ees","ena","epmi","eim","ets","ebs",
    "calme","hpl","hsc","pepl","pgev","sip",
}

_NOT_PERSON_PHRASES: set[str] = {
    "due diligence","integration plans","risk acceptance","admin rights",
    "new year","happy new","privacy statement","strong buy","prize machine",
    "sales sheet","creative panel","first amendment","general partner",
    "request create","requested for","permanent resource","forms local",
    "price index","natural gas","curve shift","coverage initiated",
    "the new","mkt perform","mkt performer","company upgraded",
    "company downgraded","lt buy","lt mkt","nt buy","nt accum",
    "lt attractive","lt outperformer","buy aggressive","maintain position",
    "firm action","date brokerage","downgrade history","view today",
}


def is_valid_entity(text: str, entity_type: str) -> bool:
    """Return True if the extracted entity passes quality filters."""
    cleaned = text.strip()
    lower   = cleaned.lower()

    if len(cleaned) < 2:
        return False
    if lower in ("nan","none","null","n/a","na",""):
        return False
    if entity_type not in ("MONEY","DATE") and cleaned.replace(" ","").isdigit():
        return False
    if lower in _STOPWORD_ENTITIES:
        return False
    if lower in _HTML_NOISE:
        return False
    if any(x in lower for x in ("http","www.",".com/",".html",".htm","cgi.")):
        return False
    if lower == "image" or lower.startswith("[image"):
        return False

    if entity_type == "PERSON":
        if lower in _NOT_PERSON_PHRASES:
            return False
        words = cleaned.split()
        if len(words) > 2 and cleaned == cleaned.upper():
            return False
        if any(c.isdigit() for c in cleaned):
            return False

    if entity_type == "ORG":
        upper = cleaned.upper().strip(".")
        if upper in US_STATE_ABBREVIATIONS:
            return False
        if lower.strip(".") in _ENRON_INTERNAL_CODES:
            return False
        if len(cleaned) <= 2 and cleaned.isalpha():
            return False
        if lower in _STOPWORD_ENTITIES:
            return False

    if entity_type == "DATE":
        if re.match(r"^\d{5}(-\d{4})?$", cleaned):
            return False
        if re.match(r"^\d{3}[\s-]\d{4}$", cleaned):
            return False

    if entity_type == "MONEY":
        if cleaned.replace("#","").strip() == "":
            return False
        if any(cleaned.lower().endswith(ext) for ext in (".xls",".doc",".pdf",".csv")):
            return False

    if entity_type == "LOCATION":
        if lower in _STOPWORD_ENTITIES:
            return False
        if lower in _HTML_NOISE:
            return False

    return True


# ---------------------------------------------------------------------------
# Regex patterns — ONLY for structured types where shape == meaning.
# PERSON / ORG / LOCATION are handled by GLiNER only (no regex).
# ---------------------------------------------------------------------------

STRUCTURED_REGEX_PATTERNS: list[tuple[str, str]] = [
    # Email addresses
    ("EMAIL",    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),

    # Dollar amounts  e.g. $2,500  /  $1.5 million
    ("MONEY",    r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand))?"),
    # Written amounts  e.g. "5 million dollars"
    ("MONEY",    r"\b\d+(?:\.\d+)?\s?(?:million|billion|thousand|usd|dollars)\b"),

    # Numeric date formats (GLiNER handles natural-language dates)
    ("DATE",     r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    ("DATE",     r"\b\d{4}-\d{2}-\d{2}\b"),

    # Project / Contract codes — structural tokens safe for regex
    ("PROJECT",  r"\bProject\s+[A-Z][A-Za-z0-9_-]+\b"),
    ("CONTRACT", r"\b(?:Contract|Agreement)\s+(?:No\.?\s*)?[A-Z0-9][A-Z0-9_-]*\b"),
]


# ---------------------------------------------------------------------------
# Entity name normalisation / resolution
# ---------------------------------------------------------------------------

def clean_span_text(text: str) -> str:
    """Remove embedded newlines and excessive whitespace from a span."""
    cleaned = re.sub(r"[\r\n\t]+", " ", str(text))
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" \t\r\n.,;:()[]{}<>\"'")


def normalize_entity_name(name: str, entity_type: str) -> str:
    """Resolve an entity mention to its canonical form.

    Examples:
        normalize_entity_name("Mike Smith", "PERSON")  -> "Michael Smith"
        normalize_entity_name("Enron Corp.", "ORG")    -> "Enron"
        normalize_entity_name("$2,500", "MONEY")       -> "$2500"
    """
    cleaned = clean_span_text(name)
    if not cleaned:
        return cleaned

    if entity_type == "PERSON":
        parts = re.sub(r"[^A-Za-z\s'-]", "", cleaned).lower().split()
        if not parts:
            return cleaned
        parts[0] = NICKNAME_MAP.get(parts[0], parts[0])
        return " ".join(p.capitalize() for p in parts)

    if entity_type == "ORG":
        org = re.sub(r"[^\w\s&'-]", "", cleaned).lower()
        org = re.sub(r"^the\s+", "", org)
        parts = org.split()
        while parts and parts[-1].rstrip(".") in ORG_SUFFIXES:
            parts.pop()
        return " ".join(parts).title() if parts else cleaned.title()

    if entity_type in {"LOCATION", "PROJECT", "CONTRACT"}:
        return cleaned.title()

    if entity_type == "VENDOR":
        cleaned = re.sub(
            r"(?i)^(vendor|supplier|contractor)\s*[:\-]?\s*", "", cleaned
        ).strip()
        return cleaned.title()

    if entity_type == "MONEY":
        return re.sub(r"\s+", "", cleaned.upper().replace(",", ""))

    if entity_type == "DATE":
        return cleaned

    return cleaned


# ---------------------------------------------------------------------------
# Mention record builder
# ---------------------------------------------------------------------------

def mention_record(
    entity_type: str,
    text: str,
    start: int,
    end: int,
    source: str,
    confidence: float,
    source_id: str,
    source_type: str,
) -> dict[str, Any]:
    """Create a single mention-level entity record.

    Raw observation: "entity X was seen at position Y in source Z".
    Includes character offsets, canonical name, and a context snippet.
    """
    clean_text = clean_span_text(text)

    if entity_type == "PERSON":
        first_word = clean_text.lower().split()[0] if clean_text.split() else ""
        if first_word in NICKNAME_MAP:
            confidence = max(0.0, confidence - 0.05)

    ctx_start = max(0, start - 150)
    ctx_end   = min(len(source), end + 150)
    context   = source[ctx_start:ctx_end].replace("\n", " ").replace("\r", " ")
    context   = re.sub(r"\s{2,}", " ", context).strip()

    return {
        "mention_id":      f"men_{uuid.uuid4().hex[:12]}",
        "entity_type":     entity_type,
        "text_span":       clean_text,
        "canonical_name":  normalize_entity_name(clean_text, entity_type),
        "start_offset":    int(start),
        "end_offset":      int(end),
        "token_start":     None,
        "token_end":       None,
        "confidence":      round(confidence, 3),
        "context_snippet": context,
        "source_id":       source_id,
        "source_type":     source_type,
        "extractor":       "unknown",
    }


# ---------------------------------------------------------------------------
# Priority table used by dedup
# ---------------------------------------------------------------------------

_TYPE_PRIORITY: dict[str, int] = {
    "PROJECT":  100,
    "CONTRACT": 100,
    "VENDOR":    95,
    "MONEY":     92,
    "DATE":      90,
    "EMAIL":     88,
    "ORG":       86,
    "PERSON":    84,
    "LOCATION":  82,
    "OTHER":     10,
}


# ---------------------------------------------------------------------------
# Main EntityExtractor class — GLiNER + targeted Regex
# ---------------------------------------------------------------------------

class EntityExtractor:
    """Semantic entity extractor using GLiNER + targeted regex patterns.

    GLiNER understands sentence context before assigning entity types,
    eliminating the false positives produced by spaCy's statistical model
    (e.g. 'LAN' → ORG, 'Thrill' → LOCATION).

    Architecture:
        Tier 1  GLiNER  — semantic NER for PERSON / ORG / LOCATION / DATE / MONEY
        Tier 2  Regex   — high-precision structured patterns (EMAIL / MONEY / DATE /
                          PROJECT / CONTRACT) where shape alone is sufficient.
    """

    def __init__(self, model_name: str = GLINER_MODEL, device: str | None = None):
        self.gliner_model = None
        self.device = device or "cpu"
        self._load_gliner(model_name)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_gliner(self, model_name: str) -> None:
        try:
            from gliner import GLiNER
            from .pipeline_helpers import detect_compute_device

            self.device = detect_compute_device()
            self.gliner_model = GLiNER.from_pretrained(model_name)

            if self.device != "cpu":
                try:
                    import torch
                    self.gliner_model = self.gliner_model.to(self.device)
                    if (
                        self.device == "cuda"
                        and os.getenv("GLINER_FP16", "0").strip() == "1"
                    ):
                        self.gliner_model = self.gliner_model.half()
                        print("GLiNER FP16 enabled (set GLINER_FP16=0 to disable)")
                    log.info("GLiNER on %s: %s", self.device, model_name)
                    print(f"GLiNER loaded on {self.device}")
                except Exception as dev_exc:
                    log.warning("Could not move GLiNER to %s: %s", self.device, dev_exc)
                    self.device = "cpu"
                    print(f"GLiNER fell back to CPU: {dev_exc}")
            else:
                log.info("GLiNER on CPU: %s", model_name)
                print("GLiNER loaded on CPU")
        except Exception as exc:
            log.warning(
                "GLiNER unavailable (%s). Falling back to regex-only extraction.", exc
            )
            print(f"GLiNER unavailable ({exc}) - regex-only extraction")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        text: str,
        source_id: str = "",
        source_type: str = "",
    ) -> list[dict[str, Any]]:
        """Extract all entity mentions from preprocessed text."""
        text = str(text or "")[:MAX_TEXT_CHARS]
        if not text.strip():
            return []

        mentions: list[dict[str, Any]] = []

        if self.gliner_model is not None:
            mentions.extend(self._extract_gliner(text, source_id, source_type))

        mentions.extend(self._extract_regex_structured(text, source_id, source_type))

        return self._dedupe_mentions(mentions)

    # ------------------------------------------------------------------
    # Tier 1: GLiNER
    # ------------------------------------------------------------------

    def _extract_gliner(
        self,
        text: str,
        source_id: str,
        source_type: str,
    ) -> list[dict[str, Any]]:
        """Run GLiNER over text in chunks and collect mention records."""
        mentions: list[dict[str, Any]] = []

        for chunk_text, chunk_offset in self._chunk_text(text, max_chars=2000):
            try:
                import torch

                with torch.inference_mode():
                    raw_entities = self.gliner_model.predict_entities(
                        chunk_text,
                        GLINER_LABELS,
                        threshold=GLINER_THRESHOLD,
                        flat_ner=True,
                    )
            except Exception as exc:
                log.warning("GLiNER prediction failed on chunk: %s", exc)
                continue

            for ent in raw_entities:
                entity_type = GLINER_LABEL_MAP.get(ent["label"].lower())
                if not entity_type:
                    continue

                span_text = ent["text"].strip()
                if len(span_text) < 2:
                    continue

                clean_text = clean_span_text(span_text)
                if not is_valid_entity(clean_text, entity_type):
                    continue

                if entity_type == "ORG" and clean_text.upper().strip(".") in US_STATE_ABBREVIATIONS:
                    continue

                abs_start = chunk_offset + ent["start"]
                abs_end   = chunk_offset + ent["end"]

                m = mention_record(
                    entity_type,
                    span_text,
                    abs_start,
                    abs_end,
                    text,
                    float(ent["score"]),
                    source_id,
                    source_type,
                )
                m["extractor"] = "gliner"
                mentions.append(m)

        return mentions

    # ------------------------------------------------------------------
    # Tier 2: Regex — structured patterns only
    # ------------------------------------------------------------------

    def _extract_regex_structured(
        self,
        text: str,
        source_id: str,
        source_type: str,
    ) -> list[dict[str, Any]]:
        """Extract entities using regex for structured / typed patterns.

        Deliberately does NOT include patterns for PERSON / ORG / LOCATION —
        those require semantic understanding and are GLiNER's responsibility.
        Adding regex for those types was the primary source of false positives
        in the previous pipeline.
        """
        mentions: list[dict[str, Any]] = []
        for entity_type, pattern in STRUCTURED_REGEX_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                span = match.group(0).strip()
                if len(span) < 2:
                    continue
                clean_text = clean_span_text(span)
                if not is_valid_entity(clean_text, entity_type):
                    continue
                m = mention_record(
                    entity_type,
                    span,
                    match.start(),
                    match.end(),
                    text,
                    0.75,
                    source_id,
                    source_type,
                )
                m["extractor"] = "regex"
                mentions.append(m)
        return mentions

    # ------------------------------------------------------------------
    # Text chunking (GLiNER token limit)
    # ------------------------------------------------------------------

    @staticmethod
    def _chunk_text(
        text: str,
        max_chars: int = 2000,
        overlap: int = 200,
    ) -> list[tuple[str, int]]:
        """Split text into overlapping chunks, returning (chunk_text, offset) pairs.

        Overlap prevents entity spans from being split across chunk boundaries.
        """
        if len(text) <= max_chars:
            return [(text, 0)]

        chunks: list[tuple[str, int]] = []
        step = max_chars - overlap
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            chunks.append((text[start:end], start))
            if end == len(text):
                break
            start += step
        return chunks

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _dedupe_mentions(
        mentions: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Remove duplicate and overlapping mentions.

        Strategy:
        1. Exact duplicates (same type + canonical_name + offsets):
           keep the one with the highest confidence.
        2. Overlapping spans: keep the span that scores highest on a
           (type_priority, span_length, confidence) tuple.
           This means a longer, higher-priority span beats a shorter,
           lower-priority sub-span.
        """
        deduped: dict[tuple[Any, ...], dict[str, Any]] = {}
        for mention in mentions:
            key = (
                mention["entity_type"],
                mention["canonical_name"].lower(),
                mention["start_offset"],
                mention["end_offset"],
            )
            existing = deduped.get(key)
            if existing is None or mention["confidence"] > existing["confidence"]:
                deduped[key] = mention

        candidates = sorted(
            deduped.values(),
            key=lambda m: (
                m["start_offset"],
                -(m["end_offset"] - m["start_offset"]),
                -_TYPE_PRIORITY.get(m["entity_type"], 0),
                -float(m["confidence"]),
            ),
        )

        selected: list[dict[str, Any]] = []

        for mention in candidates:
            m_start = mention["start_offset"]
            m_end   = mention["end_offset"]

            overlapping = [
                ex for ex in selected
                if m_start < ex["end_offset"] and m_end > ex["start_offset"]
            ]

            if not overlapping:
                selected.append(mention)
                continue

            def score(m: dict[str, Any]) -> tuple[int, int, float]:
                return (
                    _TYPE_PRIORITY.get(m["entity_type"], 0),
                    m["end_offset"] - m["start_offset"],
                    float(m["confidence"]),
                )

            mention_score = score(mention)
            keep_new = True

            for existing in overlapping:
                if mention_score <= score(existing):
                    keep_new = False
                    break

            if keep_new:
                selected = [
                    ex for ex in selected
                    if not (m_start < ex["end_offset"] and m_end > ex["start_offset"])
                ]
                selected.append(mention)

        return sorted(selected, key=lambda m: m["start_offset"])


# ---------------------------------------------------------------------------
# Cross-document entity resolution
# ---------------------------------------------------------------------------

def resolve_entities(
    mentions: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group mention records into canonical entity records.

    1. Groups by (entity_type, canonical_name) — case-insensitive.
    2. Merges cross-type collisions where one type vastly dominates
       (e.g. "Austin" appears 1× as PERSON, 40× as LOCATION → merge into LOCATION).
    3. Returns (entities_df, mentions_df).
       entities_df  — one row per canonical entity.
       mentions_df  — one row per mention, with entity_id FK.
    """
    entities_map: dict[tuple[str, str], dict[str, Any]] = {}
    mentions_out: list[dict[str, Any]] = []

    for m in mentions:
        canon = m.get("canonical_name", "").strip()
        if not canon or canon.lower() in ("nan", "none", ""):
            continue

        key = (m["entity_type"], canon.casefold())

        if key not in entities_map:
            stable_key = f"{m['entity_type']}:{canon}".lower().encode("utf-8")
            entities_map[key] = {
                "entity_id":     f"ent_{hashlib.sha1(stable_key).hexdigest()[:12]}",
                "entity_type":   m["entity_type"],
                "canonical_name": canon,
                "aliases":       set(),
                "mention_count": 0,
                "confidence":    m["confidence"],
                "created_at":    pd.Timestamp.utcnow().isoformat(),
            }

        ent = entities_map[key]
        ent["aliases"].add(m["text_span"])
        ent["mention_count"] += 1
        ent["confidence"] = max(ent["confidence"], m["confidence"])

        m_out = dict(m)
        m_out["entity_id"] = ent["entity_id"]
        mentions_out.append(m_out)

    name_groups: dict[str, list[tuple[str, str]]] = {}
    for key in entities_map:
        name_groups.setdefault(key[1], []).append(key)

    keys_to_remove: set[tuple[str, str]] = set()

    for lower_canon, keys in name_groups.items():
        if len(keys) <= 1:
            continue

        best_key = max(keys, key=lambda k: entities_map[k]["mention_count"])
        best_count = entities_map[best_key]["mention_count"]

        for k in keys:
            if k == best_key:
                continue
            if entities_map[k]["mention_count"] < best_count * 0.30:
                keys_to_remove.add(k)
                removed_id = entities_map[k]["entity_id"]
                best_ent   = entities_map[best_key]
                best_ent["aliases"].update(entities_map[k]["aliases"])
                best_ent["mention_count"] += entities_map[k]["mention_count"]
                for m_out in mentions_out:
                    if m_out["entity_id"] == removed_id:
                        m_out["entity_id"]   = best_ent["entity_id"]
                        m_out["entity_type"] = best_ent["entity_type"]

    for k in keys_to_remove:
        del entities_map[k]

    for ent in entities_map.values():
        ent["aliases"] = str(sorted(ent["aliases"]))

    entities_df = pd.DataFrame(list(entities_map.values()))
    mentions_df = pd.DataFrame(mentions_out)
    return entities_df, mentions_df


# ---------------------------------------------------------------------------
# Sentence splitting for evidence linking
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def normalize_money(raw: str) -> tuple[str, float | None]:
    """Normalize money strings like $2.5M -> $2,500,000."""
    text = raw.strip()
    lower = text.lower().replace(",", "")
    numeric = None
    try:
        m = re.search(r"[\d.]+", lower)
        if m:
            base = float(m.group())
            if "billion" in lower or re.search(r"\d+\s*b\b", lower):
                numeric = base * 1_000_000_000
            elif "million" in lower or re.search(r"\d+\s*m\b", lower):
                numeric = base * 1_000_000
            elif "thousand" in lower or re.search(r"\d+\s*k\b", lower):
                numeric = base * 1_000
            else:
                numeric = base
            if "$" in text or "usd" in lower or "dollar" in lower:
                return f"${numeric:,.0f}", numeric
            return f"${numeric:,.0f}", numeric
    except (ValueError, TypeError):
        pass
    return text, numeric


def normalize_org_name(raw: str) -> str:
    """Simple org normalization: strip suffixes, title case core tokens."""
    cleaned = re.sub(r"[^\w\s&'-]", "", raw).strip()
    lower = cleaned.lower()
    lower = re.sub(r"^the\s+", "", lower)
    parts = lower.split()
    suffixes = {"inc", "incorporated", "corp", "corporation", "llc", "ltd", "limited", "co", "company"}
    while parts and parts[-1].rstrip(".") in suffixes:
        parts.pop()
    if not parts:
        return cleaned.upper()
    core = " ".join(parts)
    return core.upper()


def resolve_entity_record(
    raw_value: str,
    entity_type: str,
    participants_df: pd.DataFrame,
    alias_map: dict[str, str],
    by_email: dict[str, dict[str, str]] | None = None,
) -> tuple[str, str | None]:
    """
    Apply resolution rules. Returns (normalized_value, participant_id).
    participant_id only set for Person matches.
    """
    from .data_loaders import clean_email, resolve_person_from_email

    raw = clean_span_text(raw_value)
    if not raw:
        return raw, None

    email_candidate = clean_email(raw) if "@" in raw else ""
    if email_candidate:
        if by_email:
            norm, pid = resolve_person_from_email(email_candidate, by_email)
            return norm, pid
        if not participants_df.empty and "normalized_email" in participants_df.columns:
            for _, prow in participants_df.iterrows():
                if clean_email(prow.get("normalized_email")) == email_candidate or clean_email(
                    prow.get("email_address")
                ) == email_candidate:
                    from .pipeline_helpers import safe_str as _ss

                    display = _ss(prow.get("display_name"))
                    if display and display != "\x01" and "@" not in display:
                        return display, str(prow.get("participant_id"))
                    return email_candidate, str(prow.get("participant_id"))
        return email_candidate, None

    display_type = TYPE_DISPLAY.get(entity_type, entity_type)

    if entity_type == "MONEY":
        norm, _ = normalize_money(raw)
        return norm, None

    if entity_type == "ORG":
        return normalize_org_name(raw), None

    if display_type == "Person" or entity_type in ("PERSON", "EMAIL"):
        key = raw.lower()
        if key in alias_map:
            canonical = alias_map[key]
            pid = _lookup_participant_id(canonical, participants_df)
            return canonical, pid
        first = key.split()[0] if key.split() else key
        if first in alias_map:
            canonical = alias_map[first]
            pid = _lookup_participant_id(canonical, participants_df)
            return canonical, pid
        norm = normalize_entity_name(raw, "PERSON")
        pid = _lookup_participant_id(norm, participants_df)
        return norm, pid

    if entity_type == "DATE":
        return raw, None

    if entity_type in {"LOCATION", "PROJECT", "CONTRACT", "VENDOR"}:
        return normalize_entity_name(raw, entity_type), None

    return raw, None


def _lookup_participant_id(display_name: str, participants_df: pd.DataFrame) -> str | None:
    if participants_df.empty or not display_name:
        return None
    match = participants_df[
        participants_df["display_name"].str.lower() == display_name.lower()
    ]
    if match.empty:
        return None
    return str(match.iloc[0]["participant_id"])


def extract_entities_for_message(
    text: str,
    message_id: str,
    thread_id: str,
    extractor: EntityExtractor,
    participants_df: pd.DataFrame,
    alias_map: dict[str, str],
    extracted_at: str,
    id_gen=None,
    body_used: str = "clean_body",
    extraction_note: str | None = None,
    by_email: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Extract + resolve entities for one message body. Returns entity table rows."""
    from .data_loaders import clean_raw_value
    from .pipeline_helpers import IdGenerator, find_span, safe_str

    if id_gen is None:
        id_gen = IdGenerator()

    mentions = extractor.extract(text, source_id=message_id, source_type="message")
    rows: list[dict[str, Any]] = []

    for m in mentions:
        conf = float(m.get("confidence", 0))
        if conf < ENTITY_CONFIDENCE_THRESHOLD:
            continue

        raw = clean_raw_value(m.get("text_span", ""))
        if not raw:
            continue
        etype = m.get("entity_type", "")
        norm, participant_id = resolve_entity_record(
            raw, etype, participants_df, alias_map, by_email=by_email
        )

        start = int(m.get("start_offset", 0))
        end = int(m.get("end_offset", 0))
        if end <= start and raw:
            start, end = find_span(text, raw)

        display_type = TYPE_DISPLAY.get(etype, etype)
        money_numeric = None
        if etype == "MONEY":
            _, money_numeric = normalize_money(raw)

        is_resolved = bool(
            participant_id and norm.strip().lower() != raw.strip().lower()
        )

        rows.append(
            {
                "entity_id": id_gen.next_entity(),
                "entity_type": display_type,
                "raw_value": raw,
                "normalized_value": norm or raw,
                "source_id": message_id,
                "thread_id": thread_id,
                "confidence_score": round(conf, 3),
                "char_start": start,
                "char_end": end,
                "participant_id": participant_id or "",
                "is_resolved": is_resolved,
                "money_numeric": money_numeric if money_numeric is not None else "",
                "body_used": body_used,
                "extraction_note": extraction_note or "",
                "extracted_at": extracted_at,
            }
        )

    return rows


def add_header_participant_entities(
    row,
    message_id: str,
    thread_id: str,
    participants_df: pd.DataFrame,
    alias_map: dict[str, str],
    extracted_at: str,
    id_gen,
    body_used: str,
    existing_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure sender (and primary recipient) appear as Person entities for event linking."""
    from .pipeline_helpers import safe_str

    extra: list[dict[str, Any]] = []
    seen_raw = {r.get("raw_value", "").lower() for r in existing_rows}

    def add_email_entity(email: str, display: str) -> None:
        email = safe_str(email).lower()
        if not email or email in seen_raw:
            return
        norm, pid = resolve_entity_record(email, "EMAIL", participants_df, alias_map)
        if not display:
            display = email
        extra.append(
            {
                "entity_id": id_gen.next_entity(),
                "entity_type": "Person",
                "raw_value": email,
                "normalized_value": norm or display,
                "source_id": message_id,
                "thread_id": thread_id,
                "confidence_score": 0.85,
                "char_start": -1,
                "char_end": -1,
                "participant_id": pid or "",
                "is_resolved": bool(pid),
                "money_numeric": "",
                "body_used": "header",
                "extraction_note": "Header participant (from/to)",
                "extracted_at": extracted_at,
            }
        )
        seen_raw.add(email)

    add_email_entity(row.get("from_email"), safe_str(row.get("sender_name")))
    to_field = safe_str(row.get("to_email"))
    if to_field:
        first_to = to_field.split(";")[0].split(",")[0].strip()
        add_email_entity(first_to, "")

    return extra


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using simple heuristics.
    
    Used by event extraction to find the best sentence containing event keywords.
    """
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(
    message_df: pd.DataFrame,
    attachment_df: pd.DataFrame | None,
    chunk_size: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run entity extraction and resolution over message + attachment DataFrames.

    Args:
        message_df:    DataFrame with at least a text column ('body' or 'body_raw')
                       and an ID column ('message_id').
        attachment_df: DataFrame with at least a text column ('text_content')
                       and an ID column ('attachment_id'). May be None.
        chunk_size:    Number of rows processed per batch (memory control).

    Returns:
        (entities_df, mentions_df) — canonical entities and raw mention records.
    """
    extractor   = EntityExtractor()
    all_mentions: list[dict[str, Any]] = []

    if message_df is not None and not message_df.empty:
        text_col = (
            "body" if "body" in message_df.columns
            else "body_raw" if "body_raw" in message_df.columns
            else message_df.columns[0]
        )
        id_col = "message_id" if "message_id" in message_df.columns else message_df.columns[0]
        total  = len(message_df)
        print(f"Processing {total} messages in chunks of {chunk_size}...")

        for i in range(0, total, chunk_size):
            chunk = message_df.iloc[i : i + chunk_size]
            print(f"  -> Messages {i}–{i + len(chunk) - 1}...")
            for _, row in chunk.iterrows():
                text = preprocess_text(row.get(text_col, ""))
                if not text:
                    continue
                source_id = str(row.get(id_col, ""))
                all_mentions.extend(extractor.extract(text, source_id, "message"))

    if attachment_df is not None and not attachment_df.empty:
        text_col = (
            "text_content" if "text_content" in attachment_df.columns
            else attachment_df.columns[0]
        )
        id_col = (
            "attachment_id" if "attachment_id" in attachment_df.columns
            else attachment_df.columns[0]
        )
        total = len(attachment_df)
        print(f"Processing {total} attachments in chunks of {chunk_size}...")

        for i in range(0, total, chunk_size):
            chunk = attachment_df.iloc[i : i + chunk_size]
            print(f"  -> Attachments {i}–{i + len(chunk) - 1}...")
            for _, row in chunk.iterrows():
                text = preprocess_text(row.get(text_col, ""))
                if not text:
                    continue
                source_id = str(row.get(id_col, ""))
                all_mentions.extend(extractor.extract(text, source_id, "attachment"))

    print(f"Resolving {len(all_mentions)} total mentions into canonical entities...")
    entities_df, mentions_df = resolve_entities(all_mentions)

    print(
        f"Done! {len(mentions_df)} mentions → {len(entities_df)} unique canonical entities."
    )
    log.info(
        "Extracted %d mentions mapped to %d unique entities.",
        len(mentions_df), len(entities_df),
    )

    if not entities_df.empty:
        print("\nEntity type distribution:")
        print(entities_df["entity_type"].value_counts().to_string())
        print("\nTop 20 entities by mention count:")
        print(
            entities_df.nlargest(20, "mention_count")[
                ["entity_type", "canonical_name", "mention_count", "confidence"]
            ].to_string()
        )



    return entities_df, mentions_df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    message_df = pd.read_csv(r"C:\Users\Mahesh A Madan\Downloads\enron_mail_20150507\final_msg_table.csv",
        nrows=100,
        low_memory=False,
    )

    try:
        attachment_df = pd.read_csv(
            os.path.join(script_dir, "final_attachment_index.csv"),
            low_memory=False,
        )
    except FileNotFoundError:
        attachment_df = None

    entities, mentions = main(message_df, attachment_df)

    entities.to_csv(os.path.join(script_dir, "entities.csv"),        index=False)
    mentions.to_csv(os.path.join(script_dir, "entity_mentions.csv"), index=False)

    print("\nSample entities:")
    print(entities.head(10).to_string())

    print("\nSample mentions (with source tracking):")
    if not mentions.empty:
        cols = ["entity_type", "canonical_name", "source_type", "source_id",
                "start_offset", "end_offset", "confidence", "extractor"]
        print(mentions[cols].head(10).to_string())