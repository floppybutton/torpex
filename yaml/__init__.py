"""A tiny stub of the PyYAML library.

Only the functions required by this repository are implemented: ``safe_load``
and ``safe_dump``. They support JSON-formatted YAML 1.2 documents (which
``safe_dump`` produces) as well as simple indentation-based ``key: value``
mappings.
"""

from __future__ import annotations

import json
from typing import Any


def safe_load(stream: Any) -> Any:  # pragma: no cover – lightweight YAML parser
    """Parse JSON-formatted YAML 1.2 or a small subset of line-based YAML."""
    if hasattr(stream, "read"):
        content = stream.read()
    else:
        content = str(stream)

    if isinstance(content, bytes):
        content = content.decode("utf-8")

    stripped = content.strip()
    if not stripped:
        return {}

    # JSON is valid YAML 1.2 and matches the output of safe_dump.
    if stripped.startswith("{") or stripped.startswith("["):
        return json.loads(stripped)

    data: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(0, data)]
    for raw_line in content.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        while stack and indent < stack[-1][0]:
            stack.pop()
        current_dict = stack[-1][1]
        if ":" not in line:
            continue
        key, val = [p.strip() for p in line.split(":", 1)]
        if val == "":
            nested: dict[str, Any] = {}
            current_dict[key] = nested
            stack.append((indent + 2, nested))
        else:
            try:
                if "." in val:
                    parsed: Any = float(val)
                else:
                    parsed = int(val)
            except ValueError:
                parsed = val
            current_dict[key] = parsed
    return data


def safe_dump(
    data: Any, stream: Any = None, sort_keys: bool = True, **kwargs: Any
) -> str | None:  # pragma: no cover
    """Dump a dict to JSON-compatible YAML 1.2."""
    dumped = json.dumps(data, indent=2, sort_keys=sort_keys)
    if stream is None:
        return dumped
    stream.write(dumped)
    return None
