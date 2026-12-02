"""Local, deterministic detection and in-memory redaction of likely secrets.

Findings keep offsets and a masked preview. Raw secret values are not stored on
the finding and are never written to configuration, logs, or the browser graph.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal


REDACTION_MARKER: str = "[REDACTED_SECRET]"
PRIVATE_KEY_PREVIEW: str = "[PRIVATE KEY BLOCK]"
SecretDecision = Literal["redact", "keep", "cancel"]

_PLACEHOLDERS = frozenset({
    "changeme", "change_me", "example", "xxx", "xxxx", "xxxxx", "none", "null",
    "true", "false", "placeholder", "replace_me", "your_api_key", "your_secret",
    "your_secret_here", "your_password", "example_token", "dummy_value", "test_value",
    "password", "secret", "token", "apikey", "api_key", "access_token", "private_key",
    "database_url", "your_token", "your_key",
})
_SENSITIVE_NAMES = (
    "DATABASE_URL",
    "ACCESS_TOKEN",
    "PRIVATE_KEY",
    "API_KEY",
    "PASSWORD",
    "SECRET",
)
_TOKEN_PREFIXES = (
    "sk-proj-", "sk-svcacct-", "sk-admin-", "sk-ant-api03-", "sk-ant-",
    "sk-or-v1-", "sk-or-", "github_pat_", "ghp_", "xoxb-", "xoxa-", "xoxp-",
    "xoxr-", "xoxs-", "AIza", "AKIA", "sk-",
)
_SIGNATURES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Anthropic API Key", re.compile(r"sk-ant-(?:api\d{2}-)?[A-Za-z0-9_-]{20,}")),
    ("OpenRouter API Key", re.compile(r"sk-or-(?:v\d+-)?[A-Za-z0-9_-]{20,}")),
    ("OpenAI API Key", re.compile(r"sk-(?!ant-|or-)(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{24,}")),
    ("GitHub Token", re.compile(r"github_pat_[A-Za-z0-9_]{22,}")),
    ("GitHub Token", re.compile(r"ghp_[A-Za-z0-9]{36}")),
    ("AWS Access Key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Google API Key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("Slack Token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("Telegram Bot Token", re.compile(r"\d{8,10}:[A-Za-z0-9_-]{35}")),
)
_BEARER = re.compile(
    r"""(?ix)(?:authorization|['\"]authorization['\"])\s*[:=]\s*['\"]?bearer\s+"""
    r"""(?P<token>[A-Za-z0-9\-._~+/]{16,}={0,2})"""
)
_BEARER_STRING = re.compile(
    r"""(?x)['\"]Bearer\s+(?P<token>[A-Za-z0-9\-._~+/]{16,}={0,2})['\"]"""
)
_PEM = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    r"[\s\S]*?-----END (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
)
_ASSIGNMENT_NAME = re.compile(
    r"(?<![A-Za-z0-9_])[\"']?(?P<name>[A-Za-z_][A-Za-z0-9_]*)[\"']?(?![A-Za-z0-9_])\s*[:=]"
)


@dataclass(frozen=True)
class SecretFinding:
    """One non-overlapping secret span in the text that will enter the prompt."""

    relative_path: str
    line_number: int
    rule_name: str
    start_offset: int
    end_offset: int
    masked_preview: str


@dataclass(frozen=True)
class _Hit:
    start: int
    end: int
    priority: int
    rule: str
    preview: str


def _placeholder_text(value: str) -> bool:
    text = value.strip()
    if len(text) >= 2 and text[0] == "<" and text[-1] == ">":
        return True
    if text and set(text) <= {"*"}:
        return True
    folded = text.casefold()
    if folded and set(folded) <= {"x"} and len(folded) >= 3:
        return True
    normalized = folded.replace("-", "_")
    if normalized in _PLACEHOLDERS or normalized.startswith("your_"):
        return True
    return False


def _strip_token_prefix(value: str) -> str:
    for prefix in _TOKEN_PREFIXES:
        if value.startswith(prefix):
            return value[len(prefix):]
    return value


def is_placeholder_secret(value: str) -> bool:
    """Return True for obvious dummy values, not for real tokens that merely contain those words."""
    stripped = value.strip()
    if _placeholder_text(stripped):
        return True
    body = _strip_token_prefix(stripped)
    return body != stripped and _placeholder_text(body)


def mask_secret(value: str) -> str:
    """Show a short non-reversible preview that is never the original value."""
    if not value or "\n" in value or "\r" in value:
        return "•••"
    shown = ""
    for prefix in _TOKEN_PREFIXES:
        if value.startswith(prefix) and len(value) > len(prefix) + 4:
            body = value[len(prefix):]
            head = body[:2] if len(prefix) > 4 else ""
            shown = prefix + head + "..." + value[-2:]
            break
    if not shown:
        if len(value) <= 8:
            shown = value[:1] + "..." + value[-1:]
        elif len(value) <= 16:
            shown = value[:2] + "..." + value[-2:]
        else:
            shown = value[:6] + "..." + value[-2:]
    if shown == value or len(shown) >= len(value):
        return "•••"
    return shown


def _sensitive_name(name: str) -> bool:
    upper = name.upper()
    for token in _SENSITIVE_NAMES:
        if upper == token or upper.endswith("_" + token) or upper.startswith(token + "_"):
            return True
    return False


def _parse_assigned_value(text: str, offset: int) -> tuple[str, int, int] | None:
    """Return the meaningful value and its absolute span, excluding surrounding quotes."""
    length = len(text)
    while offset < length and text[offset] in " \t":
        offset += 1
    if offset >= length:
        return None
    if text.startswith(('"""', "'''"), offset):
        quote = text[offset:offset + 3]
        end = text.find(quote, offset + 3)
        if end < 0:
            return None
        return text[offset + 3:end], offset + 3, end
    if text[offset] in "\"'":
        quote = text[offset]
        cursor = offset + 1
        while cursor < length:
            if text[cursor] == "\\":
                cursor += 2
                continue
            if text[cursor] == quote:
                return text[offset + 1:cursor], offset + 1, cursor
            if text[cursor] in "\r\n":
                return None
            cursor += 1
        return None
    cursor = offset
    while cursor < length and text[cursor] not in " \t\r\n,;#":
        cursor += 1
    if cursor == offset:
        return None
    return text[offset:cursor], offset, cursor


def _assignment_hits(text: str) -> list[_Hit]:
    hits: list[_Hit] = []
    for match in _ASSIGNMENT_NAME.finditer(text):
        if not _sensitive_name(match.group("name")):
            continue
        operator = text[match.end() - 1]
        previous = text[match.end() - 2] if match.end() >= 2 else ""
        following = text[match.end()] if match.end() < len(text) else ""
        if operator == "=" and (following == "=" or previous in "!<>"):
            continue
        value_at = match.end()
        if operator == ":" and following == "=":
            value_at += 1
        parsed = _parse_assigned_value(text, value_at)
        if parsed is None:
            continue
        value, start, end = parsed
        # Annotated assignments: NAME: type = "value"
        if operator == ":" and value.isidentifier():
            equals = re.match(r"\s*=", text[end:])
            if equals:
                annotated = _parse_assigned_value(text, end + equals.end())
                if annotated is not None:
                    value, start, end = annotated
        if len(value.strip()) < 8 or is_placeholder_secret(value):
            continue
        hits.append(_Hit(start, end, 2, "Sensitive assignment", mask_secret(value)))
    return hits


def _bounded(text: str, start: int, end: int) -> bool:
    """Reject signature matches glued to a longer identifier or word."""
    if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        return False
    if end < len(text) and (text[end].isalnum() or text[end] == "_"):
        return False
    return True


def _signature_hits(text: str) -> list[_Hit]:
    hits: list[_Hit] = []
    for rule, pattern in _SIGNATURES:
        for match in pattern.finditer(text):
            if not _bounded(text, match.start(), match.end()):
                continue
            value = match.group(0)
            if is_placeholder_secret(value):
                continue
            hits.append(_Hit(match.start(), match.end(), 0, rule, mask_secret(value)))
    for pattern in (_BEARER, _BEARER_STRING):
        for match in pattern.finditer(text):
            token = match.group("token")
            if is_placeholder_secret(token):
                continue
            start, end = match.start("token"), match.end("token")
            hits.append(_Hit(start, end, 0, "Bearer Token", mask_secret(token)))
    return hits


def _pem_hits(text: str) -> list[_Hit]:
    return [
        _Hit(match.start(), match.end(), 1, "Private Key", PRIVATE_KEY_PREVIEW)
        for match in _PEM.finditer(text)
    ]


def _overlaps(left: _Hit, right: _Hit) -> bool:
    return not (left.end <= right.start or left.start >= right.end)


def _resolve(hits: Sequence[_Hit]) -> list[_Hit]:
    """Prefer known signatures, then whole private-key blocks, then assignments."""
    private_keys = [hit for hit in hits if hit.priority == 1]
    rest = [hit for hit in hits if hit.priority != 1 and not any(
        key.start <= hit.start and hit.end <= key.end for key in private_keys
    )]
    ordered = sorted([*rest, *private_keys], key=lambda hit: (hit.start, hit.priority, -(hit.end - hit.start)))
    chosen: list[_Hit] = []
    for hit in ordered:
        if any(_overlaps(hit, kept) for kept in chosen):
            continue
        chosen.append(hit)
    chosen.sort(key=lambda hit: (hit.start, hit.end, hit.rule))
    return chosen


def find_secrets(relative_path: str, text: str) -> tuple[SecretFinding, ...]:
    """Detect secrets in one source snapshot. Line numbers refer to ``text``."""
    if not isinstance(text, str) or not text:
        return ()
    findings = [
        SecretFinding(
            relative_path=relative_path,
            line_number=text.count("\n", 0, hit.start) + 1,
            rule_name=hit.rule,
            start_offset=hit.start,
            end_offset=hit.end,
            masked_preview=hit.preview,
        )
        for hit in _resolve([*_signature_hits(text), *_pem_hits(text), *_assignment_hits(text)])
    ]
    findings.sort(key=lambda item: (item.line_number, item.start_offset, item.rule_name))
    return tuple(findings)


def apply_redactions(text: str, findings: Iterable[SecretFinding]) -> str:
    """Replace each span once, from right to left, without touching the original file."""
    updated = text
    for finding in sorted(findings, key=lambda item: (item.start_offset, item.end_offset), reverse=True):
        if finding.start_offset < 0 or finding.end_offset > len(updated) or finding.start_offset >= finding.end_offset:
            continue
        updated = updated[:finding.start_offset] + REDACTION_MARKER + updated[finding.end_offset:]
    return updated


def format_finding(finding: SecretFinding) -> str:
    """Russian confirmation row. The preview is already masked."""
    return (
        f"{finding.relative_path} : строка {finding.line_number} — "
        f"{finding.rule_name} — {finding.masked_preview}"
    )
