import re

REDACTED_MD_LINK_RE = re.compile(
    r"\[([^\]]+)\]\s*\(\s*\[url\]\s*\)?", re.IGNORECASE
)
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\s*\(https?://[^\)]+\)", re.IGNORECASE)
REDACTED_URL_RE = re.compile(r"\[url\]", re.IGNORECASE)
BOLD_RE = re.compile(r"\*{1,3}")
ITALIC_UNDER_RE = re.compile(r"(?<!\w)_{1,2}|_{1,2}(?!\w)")
WHITESPACE_RE = re.compile(r"\s+")


def _strip_unmatched_brackets(text: str) -> str:
    """Remove unmatched '[' or ']' while preserving paired tags like [UPD]."""
    chars = list(text)
    stack: list[int] = []

    for i, ch in enumerate(chars):
        if ch == "[":
            stack.append(i)
        elif ch == "]":
            if stack:
                stack.pop()
            else:
                chars[i] = ""

    for i in stack:
        chars[i] = ""

    return "".join(chars)


def clean_text(text: str) -> str:
    """Clean Telegram message text while preserving semantic content."""
    if not text:
        return ""

    text = REDACTED_MD_LINK_RE.sub(r"\1 ", text)
    text = MD_LINK_RE.sub(r"\1 ", text)
    text = REDACTED_URL_RE.sub(" ", text)

    text = text.replace("`", "").replace("~~", "")
    text = BOLD_RE.sub("", text)
    text = ITALIC_UNDER_RE.sub("", text)

    text = _strip_unmatched_brackets(text)
    return WHITESPACE_RE.sub(" ", text).strip()
