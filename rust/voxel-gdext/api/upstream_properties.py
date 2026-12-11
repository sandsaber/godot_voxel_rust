#!/usr/bin/env python3
"""Reads the properties upstream (C++) registers in `_bind_methods` at a commit.

The docs list a property's name and type, but not how the editor presents it:
its hint, its usage (saved, shown) and its place among the class's property
groups. Those only exist in the `ADD_PROPERTY` / `ADD_GROUP` calls, so this
module parses them out of the git object database.

The result is `{class: {"properties": [...], "groups": [...]}}`, each property
carrying `name`, `type`, and where declared its `hint`, `hint_string`, `usage`,
`setter`, `getter`, `group` and `prefix`.
"""

from __future__ import annotations

import re

BACKSLASH_N = "\\"
CHARS = "\"'"

# Values of the limits upstream formats into its range hints.
FORMAT_NUMBERS = {
    "MAX_OCTAVES": "32",
    "_MAX_OCTAVES": "32",
    "MAX_PASSES": "4",
    "MIN_MARGIN_RATIO": "0",
    "MAX_MARGIN_RATIO": "1",
    "MIN_CELL_COUNT": "2",
    "MAX_CELL_COUNT": "256",
    "MIN_PARTITION_SUBDIV": "2",
    "MAX_PARTITION_SUBDIV": "255",
}


def strip_comments(text: str) -> str:
    """Remove // and /* */ comments; string literals stay as they are."""
    out, i, n = [], 0, len(text)
    in_str = None
    while i < n:
        c = text[i]
        if in_str:
            if c == BACKSLASH_N and i + 1 < n:
                out.append(text[i : i + 2])
                i += 2
                continue
            if c == in_str:
                in_str = None
            out.append(c)
        elif c in CHARS:
            in_str = c
            out.append(c)
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        else:
            out.append(c)
        i += 1
    return "".join(out)


def balanced(text: str, start: int, open_ch: str = "(", close_ch: str = ")") -> int:
    """Index just past the close matching `text[start] == open_ch`."""
    depth, i, in_str = 0, start, None
    while i < len(text):
        c = text[i]
        if in_str:
            if c == BACKSLASH_N:
                i += 2
                continue
            if c == in_str:
                in_str = None
        elif c in CHARS:
            if len(text) >= i + 3 and text[i + 2] == c:  # a char literal such as '{'
                if text[i + 1] == open_ch:
                    depth += 1
                elif text[i + 1] == close_ch:
                    depth -= 1
                    if depth == 0:
                        return i + 3
                i += 3
                continue
            in_str = c
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError(f"unbalanced {open_ch}{close_ch} at {start}")


def split_args(text: str) -> list[str]:
    """Split `a, b, c` at top-level commas, strings and brackets respected."""
    args, depth, start, i, in_str = [], 0, 0, 0, None
    while i < len(text):
        c = text[i]
        if in_str:
            if c == BACKSLASH_N:
                i += 2
                continue
            if c == in_str:
                in_str = None
        elif c in CHARS:
            in_str = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            args.append(text[start:i].strip())
            start = i + 1
        i += 1
    tail = text[start:].strip()
    if tail:
        args.append(tail)
    return args


def unquote(s: str) -> str | None:
    m = re.match(r'^"(.*)"$', s, re.S)
    return m.group(1) if m else None


def expand_macros(body: str) -> str:
    """Expand the single-line function-local `#define NAME(a, b) ...` macros
    that gather repeated registrations (a debug flag per line)."""
    macros, out_lines = {}, []
    for line in body.split("\n"):
        m = re.match(r"\s*#define\s+(\w+)\(([^)]*)\)\s*(.+)$", line)
        if m:
            macros[m.group(1)] = ([p.strip() for p in m.group(2).split(",")], m.group(3))
            continue
        out_lines.append(line)
    body = "\n".join(out_lines)
    while True:
        changed = False
        for name, (params, text) in macros.items():
            m = re.search(r"\b%s\s*\(" % name, body)
            if not m:
                continue
            end = balanced(body, m.end() - 1)
            args = split_args(body[m.end() : end - 1])
            replaced = text
            for param, arg in zip(params, args):
                replaced = re.sub(r"\b%s\b" % param, lambda _m, a=arg: a, replaced)
            body = body[: m.start()] + replaced + body[end:]
            changed = True
        if not changed:
            return body


def string_consts(body: str) -> dict[str, str]:
    found = {}
    for m in re.finditer(r'String\s+(\w+)\s*=\s*("(?:[^"\\]|\\.)*")\s*;', body):
        found[m.group(1)] = m.group(2)[1:-1]
    return found


def parse_property_info(arg: str, consts: dict[str, str], defines: dict[str, str]) -> dict | None:
    """`Variant::TYPE, "name"[, HINT[, "hint_string"[, USAGE[, "class"]]]]`."""
    arg = arg.strip()
    if not arg.startswith("PropertyInfo("):
        return None
    open_index = len("PropertyInfo(") - 1
    args = split_args(arg[len("PropertyInfo(") : balanced(arg, open_index) - 1])
    name = unquote(args[1])
    info = {"type": args[0].replace("Variant::", ""), "name": name if name is not None else args[1]}

    def resolve(s: str) -> str:
        quoted = unquote(s)
        if quoted is not None:
            return quoted
        s = s.strip()
        if s in consts:
            return consts[s]
        # `Class::get_class_static()` names that class; some are wrapped in a macro.
        m = re.match(r"^(?:MAKE_RESOURCE_TYPE_HINT\()?((?:\w+::)*\w+)::get_class_static\(\)\)?$", s)
        if m:
            return m.group(1).split("::")[-1]
        if s == 'String::num_int64(Variant::AABB) + ":"':
            return "16:"
        m = re.match(r'^(?:String\()?"([^"]*)"\)?\.format\(varray\(([^)]*)\)\)$', s) or re.match(
            r'^vformat\("([^"]*)",\s*(.*)\)$', s
        )
        if m:
            fmt = m.group(1)
            values = [FORMAT_NUMBERS.get(v.strip(), v.strip()) for v in m.group(2).split(",")]
            if "{0}" in fmt:
                for n, value in enumerate(values):
                    fmt = fmt.replace("{%d}" % n, value)
                return fmt
            return re.sub(r"%d", lambda _m: values.pop(0), fmt)
        return defines.get(s.split("::")[-1], defines.get(s, "?" + s))

    if len(args) > 2 and args[2].strip() != "PROPERTY_HINT_NONE":
        info["hint"] = args[2].strip().replace("PROPERTY_HINT_", "")
    if len(args) > 3:
        info["hint_string"] = resolve(args[3])
    if len(args) > 4:
        info["usage"] = re.sub(r"\s+", "", args[4].strip()).replace("PROPERTY_USAGE_", "")
    if len(args) > 5:
        info["class_name"] = unquote(args[5]) or args[5]
    return info


def parse_bind_methods(text: str, defines: dict[str, str]) -> dict[str, dict]:
    """The properties each `Class::_bind_methods` of one source file registers."""
    text = strip_comments(text.replace(BACKSLASH_N + "\n", " "))
    results: dict[str, dict] = {}
    for m in re.finditer(r"\b(\w+)::_bind_methods\s*\(\s*\)\s*\{", text):
        end = balanced(text, m.end() - 1, "{", "}")
        body = expand_macros(text[m.end() : end - 1])
        consts = string_consts(body)
        properties, groups, position, group, prefix = [], [], 0, None, ""
        for call in re.finditer(r"\b(ADD_PROPERTYI?|ADD_GROUP)\s*\(", body):
            if call.start() < position:
                continue  # inside an already-parsed call
            end = balanced(body, call.end() - 1)
            args = split_args(body[call.end() : end - 1])
            position = end
            if call.group(1) == "ADD_GROUP":
                group = unquote(args[0])
                if group is None:  # a named constant
                    group = defines.get(args[0].split("::")[-1], "?" + args[0])
                prefix = unquote(args[1]) if len(args) > 1 else ""
                groups.append({"group": group, "prefix": prefix})
                continue
            info = parse_property_info(args[0], consts, defines)
            if info is None:
                info = {"name": "?", "raw": args[0]}
            info["setter"] = unquote(args[1]) if len(args) > 1 else None
            info["getter"] = unquote(args[2]) if len(args) > 2 else None
            if group is not None:
                info["group"] = group
                info["prefix"] = prefix
            properties.append(info)
        if properties or groups:
            results[m.group(1)] = {"properties": properties, "groups": groups}
    return results


def collect_defines(texts: dict[str, str]) -> dict[str, str]:
    """The named string constants a `PropertyInfo` may take its hint from."""
    found: dict[str, str] = {}
    for text in texts.values():
        text = strip_comments(text.replace(BACKSLASH_N + "\n", " "))
        for pattern, key_group in (
            # `const char *const NAME = "..."`
            (r'const\s+char\s*\*\s*const\s+(\w+)\s*=\s*("(?:[^"\\]|\\.)*")\s*;', 1),
            # `const char *Class::NAME = "..."`: the variable is named after the `::`.
            (r'const\s+char\s*\*\s*\w+::(\w+)\s*=\s*("(?:[^"\\]|\\.)*")\s*;', 1),
            (r'(?:const\s+(?:char\s*\*|String|char)\s*|\s)(\w+)\s*(?:\[\])?\s*=\s*("(?:[^"\\]|\\.)*")\s*;', 1),
            (r'#define\s+(\w+)\s+("(?:[^"\\]|\\.)*")\s*$', 1),
        ):
            for m in re.finditer(pattern, text, re.M):
                # The value is the one group that is a quoted string.
                quoted = [g for g in m.groups() if g and g.startswith('"')]
                if quoted:
                    found.setdefault(m.group(key_group), quoted[0][1:-1])
    return found


def cat_file_batch(objects: list[str]) -> bytes:
    """The contents of `objects` (one per line), as `git cat-file --batch` gives
    them. Run in the repository."""
    import subprocess

    result = subprocess.run(
        ["git", "cat-file", "--batch"],
        input=("\n".join(objects) + "\n").encode(),
        capture_output=True,
        check=True,
    )
    return result.stdout


def upstream_properties(commit: str, git, batch=cat_file_batch) -> dict[str, dict]:
    """Properties registered by every upstream class at `commit`.

    `git(*arguments)` runs git in the repository and returns its stdout;
    `batch(objects)` returns the contents of object ids, in order.
    """
    wanted = []
    for line in git("ls-tree", "-r", commit).splitlines():
        parts = line.split(None, 3)
        if (
            len(parts) == 4
            and parts[1] == "blob"
            and parts[3].endswith((".cpp", ".h", ".hpp"))
            and not parts[3].startswith(("thirdparty/", "tests/", "doc/"))
        ):
            wanted.append((parts[2], parts[3]))
    contents = batch([oid for oid, _ in wanted])
    texts: dict[str, str] = {}
    offset = 0
    for oid, path in wanted:
        end = contents.index(b"\n", offset)
        size = int(contents[offset:end].split()[2])
        texts[path] = contents[end + 1 : end + 1 + size].decode("utf-8", errors="replace")
        offset = end + 1 + size + 1
    defines = collect_defines(texts)
    classes: dict[str, dict] = {}
    for path, text in texts.items():
        if path.startswith("editor/") and not path.startswith("editor/graph/"):
            continue
        for name, data in parse_bind_methods(text, defines).items():
            classes[name] = data
    return classes
