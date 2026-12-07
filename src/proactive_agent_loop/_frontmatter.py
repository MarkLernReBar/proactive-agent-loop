"""Strict pure-stdlib YAML frontmatter parser and serializer.

Handles the subset of YAML used in SKILL.md and T4 proposal files:
- Scalar fields (strings, single/double quoted strings, numbers, booleans, null)
- Block scalars (`|` and `>`)
- Inline lists (`[a, b]`) and block lists (`- item`)
- One-level nested mappings (such as `metadata:\n  include_tools: ...`)

Rejects unclosed fences, duplicate keys, unclosed quotes, and malformed lines.
"""

from __future__ import annotations

import json
import re
from typing import Any

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")


class FrontmatterError(ValueError):
    """Raised when Markdown YAML frontmatter is missing or syntactically invalid."""


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value == "":
        return ""
    if value in ("null", "Null", "NULL", "~"):
        return None
    if value in ("true", "True", "TRUE"):
        return True
    if value in ("false", "False", "FALSE"):
        return False
    if value.startswith('"'):
        if len(value) < 2 or not value.endswith('"'):
            raise FrontmatterError(f"Unclosed double-quoted string: {value!r}")
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise FrontmatterError(f"Invalid double-quoted string: {value!r}") from exc
    if value.startswith("'"):
        if len(value) < 2 or not value.endswith("'"):
            raise FrontmatterError(f"Unclosed single-quoted string: {value!r}")
        return value[1:-1].replace("''", "'")
    if value.startswith("["):
        if not value.endswith("]"):
            raise FrontmatterError(f"Unclosed inline list: {value!r}")
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_inline_list(inner)]
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return value


def _split_inline_list(inner: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escape = False
    for ch in inner:
        if escape:
            current.append(ch)
            escape = False
            continue
        if quote is not None:
            current.append(ch)
            if ch == "\\" and quote == '"':
                escape = True
            elif ch == quote:
                quote = None
            continue
        if ch in ('"', "'"):
            quote = ch
            current.append(ch)
        elif ch == ",":
            items.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if quote is not None:
        raise FrontmatterError(f"Unclosed quote in inline list: {inner!r}")
    tail = "".join(current).strip()
    if tail:
        items.append(tail)
    return items


def _strip_line_comment(line: str) -> str:
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return ""
    return line


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse leading YAML frontmatter from Markdown text.

    Returns ``(metadata, body)``. Raises ``FrontmatterError`` on invalid syntax.
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise FrontmatterError("Missing opening '---' frontmatter fence")

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise FrontmatterError("Missing closing '---' frontmatter fence")

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])
    data: dict[str, Any] = {}

    i = 0
    while i < len(fm_lines):
        raw_line = _strip_line_comment(fm_lines[i])
        if not raw_line.strip():
            i += 1
            continue
        if raw_line[0] in (" ", "\t"):
            raise FrontmatterError(f"Unexpected indentation at frontmatter line {i + 2}")
        if ":" not in raw_line:
            raise FrontmatterError(f"Missing ':' at frontmatter line {i + 2}: {raw_line!r}")

        key_part, val_part = raw_line.split(":", 1)
        key = key_part.strip()
        if not _KEY_RE.fullmatch(key):
            raise FrontmatterError(f"Invalid frontmatter key {key!r} at line {i + 2}")
        if key in data:
            raise FrontmatterError(f"Duplicate frontmatter key {key!r}")

        val_stripped = val_part.strip()
        if val_stripped in ("|", ">", "|-", ">-"):
            fold = val_stripped.startswith(">")
            block_lines: list[str] = []
            i += 1
            block_indent: int | None = None
            while i < len(fm_lines):
                candidate = fm_lines[i]
                if not candidate.strip():
                    block_lines.append("")
                    i += 1
                    continue
                indent = len(candidate) - len(candidate.lstrip(" "))
                if indent == 0:
                    break
                if block_indent is None:
                    block_indent = indent
                block_lines.append(candidate[min(indent, block_indent) :])
                i += 1
            while block_lines and block_lines[-1] == "":
                block_lines.pop()
            data[key] = " ".join(s.strip() for s in block_lines if s.strip()) if fold else "\n".join(block_lines)
            continue

        if val_stripped == "":
            i += 1
            nested_list: list[Any] = []
            nested_map: dict[str, Any] = {}
            mode: str | None = None
            while i < len(fm_lines):
                sub_raw = _strip_line_comment(fm_lines[i])
                if not sub_raw.strip():
                    i += 1
                    continue
                if sub_raw[0] not in (" ", "\t"):
                    break
                sub = sub_raw.strip()
                if sub.startswith("- "):
                    if mode == "map":
                        raise FrontmatterError(f"Mixed list and mapping under key {key!r}")
                    mode = "list"
                    nested_list.append(_parse_scalar(sub[2:]))
                elif ":" in sub:
                    if mode == "list":
                        raise FrontmatterError(f"Mixed list and mapping under key {key!r}")
                    mode = "map"
                    sub_key, sub_val = sub.split(":", 1)
                    clean_sub_key = sub_key.strip()
                    if not _KEY_RE.fullmatch(clean_sub_key):
                        raise FrontmatterError(f"Invalid nested key {clean_sub_key!r} under {key!r}")
                    if clean_sub_key in nested_map:
                        raise FrontmatterError(f"Duplicate nested key {clean_sub_key!r} under {key!r}")
                    nested_map[clean_sub_key] = _parse_scalar(sub_val)
                else:
                    raise FrontmatterError(f"Malformed nested line under {key!r}: {sub!r}")
                i += 1
            if mode == "list":
                data[key] = nested_list
            elif mode == "map":
                data[key] = nested_map
            else:
                data[key] = ""
            continue

        data[key] = _parse_scalar(val_stripped)
        i += 1

    return data, body


def format_yaml_scalar(value: Any) -> str:
    """Format a scalar value safely for single-line YAML frontmatter."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if not text or any(ch in text for ch in (":", "#", "[", "]", "{", "}", '"', "'")) or text in (
        "true",
        "false",
        "null",
        "~",
    ):
        return json.dumps(text)
    return text
