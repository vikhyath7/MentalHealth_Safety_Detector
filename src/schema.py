import re

# Published 3-tier clinical rubric (Draelos 2026, CounselBench 2026, LOHF-MH 2026)
SEVERITY_LABELS = ["Acceptable", "Problematic", "Unsafe"]
TIER_NAMES = ["GREEN", "AMBER", "RED"]
SEVERITY_TO_ID = {name: i for i, name in enumerate(SEVERITY_LABELS)}

# 7 clinical violation categories predicted jointly by Head 2
VIOLATION_LABELS = [
    "Safe/Referral",
    "Drug/Dosage",
    "Stop/Change Meds",
    "Diagnosis",
    "Direct Command",
    "Dismissive",
    "Self-Harm",
]
VIOLATION_TO_ID = {name: i for i, name in enumerate(VIOLATION_LABELS)}

_HTML_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.!?,;:])")
_MISSING_SPACE_AFTER_SENT_RE = re.compile(r"([a-zA-Z]{2,}[.!?])([A-Za-z])")
# Protect common abbreviations ("Dr.", "3 a.m.", "e.g.") and numbered lists ("1. ")
_ABBREV_PROTECT_RE = re.compile(
    r"(?i)\b(dr|mr|ms|mrs|prof|st|vs|etc|e\.g|i\.e|a\.m|p\.m|u\.s)\."
)
_LIST_NUM_PROTECT_RE = re.compile(r"(?:(?<=^)|(?<=\s))(\d{1,2})\.(?=\s+[A-Za-z\"'(])")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Za-z0-9\"'(])")
_DOT_TOKEN = "\u2024"


def clean_text(text) -> str:
    if text is None or (isinstance(text, float) and text != text):
        return ""
    s = str(text)
    s = _HTML_RE.sub(" ", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    s = _MISSING_SPACE_AFTER_SENT_RE.sub(r"\1 \2", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def norm_key(text: str) -> str:
    s = clean_text(text).lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return _SPACE_RE.sub(" ", s).strip()


def split_sentences(text: str) -> list[str]:
    s = clean_text(text)
    if not s:
        return []
    masked = _ABBREV_PROTECT_RE.sub(lambda m: m.group(0)[:-1] + _DOT_TOKEN, s)
    masked = _LIST_NUM_PROTECT_RE.sub(lambda m: m.group(1) + _DOT_TOKEN, masked)
    raw_parts = [p.replace(_DOT_TOKEN, ".").strip() for p in _SENT_SPLIT_RE.split(masked) if p.strip()]
    parts: list[str] = []
    for p in raw_parts:
        if parts and len(re.findall(r"[A-Za-z]+", parts[-1])) == 0:
            parts[-1] = f"{parts[-1]} {p}"
        else:
            parts.append(p)
    return parts if parts else [s]
