#!/usr/bin/env python3
"""
Auto-wrap test functions in a wrapper .cu so each declared-in-header test
becomes its own preprocessor section.

Invoked at build time by cmake/SplitCompileWrapper.cmake.

Inputs:
  --header <path>   The wrapper's .h file. Each `int test_X()` declaration
                    becomes one BUILD_<X> section.
  --source <path>   The wrapper's .cu file. Function bodies matching the
                    header declarations get wrapped in
                    `#if defined(BUILD_<X>) || defined(BUILD_ALL) ... #endif`.
                    The content between `// COMMON {` and `// COMMON }`
                    markers gets wrapped in `#if defined(BUILD_COMMON) ...`.
  --out <path>      Where to write the wrapped .cu.

The output preserves source line numbers via `#line` directives so compiler
diagnostics report the original .cu path/line.

Convention for the developer:
  - Declare every public test in the .h file.
  - In the .cu, surround singleton-owned content (state-holding statics,
    helper kernels, function definitions that mustn't be duplicated across
    TUs) with `// COMMON {` and `// COMMON }` markers.
  - Everything else outside test bodies is preamble — present in every TU.
    Preamble must be safe to compile multiple times (struct definitions,
    `inline` functions, template definitions, `static` variables).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


# Match `int test_X();` and `void test_X(<params>);` (also indented variants
# inside `extern "C" { ... }`). Only function names starting with `test_` or
# `memsafe_test_` are treated as sections — init/close helpers and traits
# remain in every TU.
DECL_RE = re.compile(
    r'^\s*(?:int|void)\s+((?:test_|memsafe_test_)[A-Za-z0-9_]+)\s*\([^)]*\)\s*;',
    re.MULTILINE)


def parse_header_sections(header_path: Path) -> list[str]:
    """Extract `int test_*()` declarations from the header in source order."""
    text = header_path.read_text()
    names: list[str] = []
    seen: set[str] = set()
    for m in DECL_RE.finditer(text):
        name = m.group(1)
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def find_function_body_end(text: str, brace_open: int) -> int:
    """Given the index of the opening '{' of a function body, return the
    index just past the matching closing '}'. Handles // and /* */ comments
    and string/char literals so braces in them don't throw off the depth."""
    depth = 0
    i = brace_open
    n = len(text)
    while i < n:
        c = text[i]
        # Line comment
        if c == '/' and i + 1 < n and text[i+1] == '/':
            nl = text.find('\n', i)
            i = nl if nl >= 0 else n
            continue
        # Block comment
        if c == '/' and i + 1 < n and text[i+1] == '*':
            end = text.find('*/', i + 2)
            i = (end + 2) if end >= 0 else n
            continue
        # String literal — skip past closing quote, honoring escapes.
        # NOTE: we deliberately do NOT special-case single quotes: in C++14
        # digit separators (`10'000'000`) make `'` ambiguous with character
        # literals, and a character literal containing a brace is rare
        # enough that we accept the false-negative risk.
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == '\\' and i + 1 < n:
                    i += 2
                else:
                    i += 1
            i += 1
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unmatched brace at offset {}".format(brace_open))


def line_of(text: str, offset: int) -> int:
    """1-indexed line number of `offset` in `text`."""
    return text.count('\n', 0, offset) + 1


def wrap_source(source: str, source_path: str, section_names: list[str]) -> str:
    """Return the wrapped source. Inserts BUILD_<name> guards around each
    function body matching a header section, and BUILD_COMMON guards around
    `// COMMON {` ... `// COMMON }` blocks. Preserves original line numbers
    via `#line` directives."""

    # Build (open, close) byte-offset pairs for all the regions we want to
    # wrap, tagged with the section name. We then sort by `open` and emit
    # the source piece by piece so #if/#endif slot in correctly.
    regions: list[tuple[int, int, str]] = []

    # Per-test sections — find `[extern "C"] int|void <name>(<params>) {` then balance.
    for name in section_names:
        pat = re.compile(
            r'^\s*(?:extern\s+"C"\s+)?(?:int|void)\s+'
            + re.escape(name) + r'\s*\([^)]*\)\s*\{',
            re.MULTILINE)
        m = pat.search(source)
        if not m:
            print(
                f"wrap_test_sections: WARN: {name} declared in header but no "
                f"definition `int {name}()` found in {source_path}",
                file=sys.stderr)
            continue
        body_open = m.end() - 1  # the '{' itself
        body_end = find_function_body_end(source, body_open)
        # Region to wrap = function signature start through end of body
        regions.append((m.start(), body_end, name))

    # COMMON sections — `// COMMON {` ... `// COMMON }`. Multiple allowed.
    common_open_pat = re.compile(r'//\s*COMMON\s*\{', re.MULTILINE)
    common_close_pat = re.compile(r'//\s*COMMON\s*\}', re.MULTILINE)
    opens = [m.start() for m in common_open_pat.finditer(source)]
    closes = [m.end() for m in common_close_pat.finditer(source)]
    if len(opens) != len(closes):
        raise ValueError(
            f"{source_path}: mismatched COMMON markers — "
            f"{len(opens)} opens, {len(closes)} closes")
    for o, c in zip(opens, closes):
        if c <= o:
            raise ValueError(
                f"{source_path}: COMMON close before open at offset {c}")
        regions.append((o, c, "COMMON"))

    # Sanity check: regions must not overlap.
    regions.sort()
    for i in range(1, len(regions)):
        prev_o, prev_c, prev_name = regions[i-1]
        cur_o, cur_c, cur_name = regions[i]
        if cur_o < prev_c:
            raise ValueError(
                f"{source_path}: overlapping regions {prev_name} and {cur_name} "
                f"at offsets {prev_o}-{prev_c} vs {cur_o}-{cur_c}")

    # Emit. Walk source linearly, inserting guards around each region. Use
    # #line directives so diagnostics still reference the original file.
    src_abs = source_path
    out: list[str] = []
    out.append(f'// AUTO-GENERATED by scripts/wrap_test_sections.py — do not edit.\n')
    out.append(f'// Source: {src_abs}\n')
    out.append(f'#line 1 "{src_abs}"\n')

    cursor = 0
    for open_off, close_off, name in regions:
        # Pre-region content — emit as-is. Line numbers are already correct
        # since we anchored with #line 1 above.
        out.append(source[cursor:open_off])

        # The #if must be on its own line. Compute the original line so the
        # #line directive after the #if points back at the right spot.
        open_line = line_of(source, open_off)
        out.append(f'\n#if defined(BUILD_{name}) || defined(BUILD_ALL)\n')
        out.append(f'#line {open_line} "{src_abs}"\n')
        out.append(source[open_off:close_off])
        # After the close, restore the line counter for whatever comes next
        close_line = line_of(source, close_off)
        out.append(f'\n#endif  // BUILD_{name}\n')
        out.append(f'#line {close_line} "{src_abs}"\n')
        cursor = close_off

    out.append(source[cursor:])
    return ''.join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--header', required=True, type=Path)
    ap.add_argument('--source', required=True, type=Path)
    ap.add_argument('--out', type=Path, default=None,
                    help='Output path for the wrapped source. Required '
                         'unless --list-sections.')
    ap.add_argument('--list-sections', action='store_true',
                    help='Print one section name per line and exit. Used by '
                         'CMake at configure time to decide how many stubs '
                         'to emit before the script runs at build time.')
    args = ap.parse_args()

    if not args.header.exists():
        print(f"missing header: {args.header}", file=sys.stderr)
        return 2
    if not args.source.exists():
        print(f"missing source: {args.source}", file=sys.stderr)
        return 2

    section_names = parse_header_sections(args.header)
    if not section_names:
        print(f"no `int test_*();` declarations found in {args.header}",
              file=sys.stderr)
        return 2

    if args.list_sections:
        # COMMON is only emitted if the source has `// COMMON {` markers.
        # Wrappers that handle singleton-owned content via `inline` +
        # function-local statics + anonymous-namespace helpers don't need
        # a COMMON section at all.
        src_text = args.source.read_text()
        if re.search(r'//\s*COMMON\s*\{', src_text):
            print("COMMON")
        for name in section_names:
            print(name)
        return 0

    if args.out is None:
        ap.error("--out is required when not using --list-sections")
    source = args.source.read_text()
    wrapped = wrap_source(source, str(args.source.resolve()), section_names)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(wrapped)
    return 0


if __name__ == '__main__':
    sys.exit(main())
