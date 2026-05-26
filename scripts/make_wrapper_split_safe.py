#!/usr/bin/env python3
"""
Convert a test wrapper .cu to be safe for per-test compile-time splitting.

Applies the following mechanical transformations:
  - `^__global__ void NAME(...)` → `^static __global__ void NAME(...)`
    Helper kernels with internal linkage so per-TU duplicates don't ODR-clash.
  - `^void NAME(...)` where NAME starts with `ensure_`, `andes_`, `memsafe_`,
    or matches some other init/close helper pattern: prepend `inline`. These
    are the singleton-owned utilities (allocator init, etc.) — `inline` lets
    every TU define its own copy; function-local statics ensure shared
    one-time-init semantics under C++17 inline rules.
  - Adds `// ANDES_SPLIT_OK` marker at the top so ConfigureTestExecutable
    routes the file through split_compile_wrapper.

Patterns that CANNOT be auto-fixed cause the script to report them and skip
the file (no changes made). These need a human review:
  - file-scope mutable variables that aren't `static` or `inline`
  - free functions called from tests but defined here with no `inline` / `static`
    decoration (would multiply-define across TUs)

Usage:
  make_wrapper_split_safe.py path/to/wrapper.cu

After running, run a build to confirm. If the build breaks, undo with git
checkout and investigate the unsafe patterns.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Function names that we KNOW are singleton-owned init/close helpers and
# should be made inline. Anything else file-scope that isn't a test, kernel,
# functor struct, or template is treated as unsafe and reported.
INLINE_PREFIXES = (
    'ensure_', 'andes_init', 'andes_close', 'andes_test_',
    'memsafe_init', 'memsafe_close', 'memsafe_poison_enabled',
    'memsafe_track_enabled',
)

ALREADY_SPLIT_MARKER = 'ANDES_SPLIT_OK'


def _find_function_body_end(text: str, brace_open: int) -> int:
    """Return offset just past the closing `}` matching `text[brace_open]`."""
    depth = 0
    i = brace_open
    n = len(text)
    while i < n:
        c = text[i]
        if c == '/' and i + 1 < n and text[i+1] == '/':
            nl = text.find('\n', i)
            i = nl if nl >= 0 else n
            continue
        if c == '/' and i + 1 < n and text[i+1] == '*':
            end = text.find('*/', i + 2)
            i = (end + 2) if end >= 0 else n
            continue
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
    raise ValueError("unmatched brace")


def header_has_non_test_public_api(header_text: str) -> list[str]:
    """Look for declarations in the matching .h that are NOT `test_*`. These
    are public API helpers (e.g. andes_init, memsafe_init) that get called
    from the test .cpp — splitting the wrapper requires them to live in
    exactly one TU, which the simple inline+anonymous-namespace approach
    can't deliver. We refuse to convert wrappers that contain them so the
    developer can either add a COMMON section by hand or leave the wrapper
    monolithic."""
    pat = re.compile(
        r'^\s*(?:int|void|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*;',
        re.MULTILINE)
    leaks: list[str] = []
    for m in pat.finditer(header_text):
        name = m.group(1)
        if name.startswith('test_') or name.startswith('memsafe_test_'):
            continue
        leaks.append(name)
    return leaks


def transform(text: str, header_text: str | None = None) -> tuple[str, list[str]]:
    """Apply the transforms. Returns (new_text, list_of_warnings)."""
    warnings: list[str] = []

    if ALREADY_SPLIT_MARKER in text[:2048]:
        warnings.append("file already has ANDES_SPLIT_OK marker; skipping")
        return text, warnings

    # If the header declares non-test public API (called from the .cpp),
    # the simple split convention can't host those safely. Bail out.
    if header_text is not None:
        leaks = header_has_non_test_public_api(header_text)
        if leaks:
            warnings.append(
                f"matching .h declares non-test public API ({', '.join(leaks)}) — "
                f"these need external linkage from the .cpp. Skipping; leaving "
                f"wrapper monolithic. To enable split, wrap their definitions "
                f"in `// COMMON {{ ... // COMMON }}` markers and re-run.")
            return text, warnings

    out = text

    # Pass 1a: `__global__ void X(...)` at start of line → `static __global__`
    # (regex won't double-prefix if already `static __global__`).
    out = re.sub(
        r'^__global__(\s+(?:void|[A-Za-z_])\s)',
        r'static __global__\1',
        out,
        flags=re.MULTILINE,
    )
    # Pass 1b: `__device__ <type> <name>` and `__constant__ <type> <name>` at
    # file scope → mark `static` so each split TU has its own private copy
    # (otherwise the symbol multiply-defines across the per-test .o files
    # nvlink merges into the test executable).
    out = re.sub(
        r'^(__device__|__constant__)(\s+[A-Za-z_])',
        r'static \1\2',
        out,
        flags=re.MULTILINE,
    )

    # Pass 2: `void <init-name>(...)` at start of line → `inline void ...`
    # Only for the whitelisted prefixes, and only if not already inline.
    def _maybe_inline(m: re.Match) -> str:
        ret, name, tail = m.group(1), m.group(2), m.group(3)
        if any(name.startswith(p) for p in INLINE_PREFIXES):
            return f'inline {ret}{name}{tail}'
        return m.group(0)

    # Return-type prefix accepts `void`, `bool`, `int` (the actual return
    # types we see across wrappers) plus optional CUDA decorators (__host__,
    # __device__, __host__ __device__) that appear before the type.
    return_prefix = (
        r'(?:(?:__host__\s+)?(?:__device__\s+)?(?:__host__\s+)?'
        r'(?:bool|void|int))\s+'
    )
    out = re.sub(
        r'^(' + return_prefix + r')([A-Za-z_][A-Za-z0-9_]*)(\s*\([^)]*\)\s*\{)',
        _maybe_inline,
        out,
        flags=re.MULTILINE,
    )

    # Pass 3: move file-scope `static bool/int <NAME> = <init>;` into the
    # body of the first init helper (now inline) that references it. With
    # `inline` + a per-TU file-scope static, every TU's first call would
    # re-init the allocator. C++17 inline + function-local-static is the
    # right fix: the static is unified across TUs.
    init_prefix_alt = '|'.join(re.escape(p) for p in INLINE_PREFIXES)
    init_fn_pat = re.compile(
        r'^inline\s+' + return_prefix
        + r'((?:' + init_prefix_alt + r')[A-Za-z0-9_]*)\s*\([^)]*\)\s*\{',
        re.MULTILINE,
    )
    static_decl_pat = re.compile(
        r'^static\s+(bool|int)\s+(\w+)\s*=\s*([^;]+);[ \t]*\n',
        re.MULTILINE,
    )

    # Plan moves: (file_scope_decl_match, owner_fn_match)
    moves: list[tuple[re.Match, re.Match]] = []
    for decl in list(static_decl_pat.finditer(out)):
        var = decl.group(2)
        owner = None
        for fn in init_fn_pat.finditer(out, decl.end()):
            body_open = fn.end() - 1  # the '{'
            body_end = _find_function_body_end(out, body_open)
            if re.search(r'\b' + re.escape(var) + r'\b', out[body_open:body_end]):
                owner = fn
                break
        if owner is None:
            warnings.append(
                f"file-scope `static {decl.group(1)} {var}` at line "
                f"{out.count(chr(10), 0, decl.start())+1}: no inline init "
                f"helper references it; will likely cause per-TU init under split.")
            continue
        moves.append((decl, owner))
        warnings.append(
            f"moved `static {decl.group(1)} {var}` into {owner.group(1)}() "
            f"as a function-local static")

    # Apply: insertions first (bottom-up so offsets stay valid for higher
    # positions we haven't touched yet), then re-find and delete the
    # file-scope decls by name.
    moves.sort(key=lambda mv: mv[1].end(), reverse=True)
    var_names_to_delete: list[str] = []
    for decl, owner in moves:
        body_open = owner.end() - 1
        body_end = _find_function_body_end(out, body_open)
        indent_m = re.search(r'\n([ \t]+)\S', out[body_open:body_end])
        indent = indent_m.group(1) if indent_m else '    '
        moved_decl = (
            f"\n{indent}static {decl.group(1)} {decl.group(2)} = "
            f"{decl.group(3)};\n"
        )
        # Insert right after the opening `{` of the owner function.
        out = out[:owner.end()] + moved_decl + out[owner.end():]
        var_names_to_delete.append(decl.group(2))
    # Now delete each original file-scope declaration. Offsets have shifted,
    # so re-find by name.
    for var in var_names_to_delete:
        del_pat = re.compile(
            r'^static\s+(?:bool|int)\s+' + re.escape(var)
            + r'\s*=\s*[^;]+;[ \t]*\n',
            re.MULTILINE,
        )
        out = del_pat.sub('', out, count=1)

    # Pass 4: marker — first line so the cmake scan picks it up.
    marker = (
        "// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.\n"
        "//   * helper __global__ kernels are `static` (internal linkage)\n"
        "//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`\n"
        "//   * file-scope init-guard statics moved inside their inline owner.\n"
        "// If a build breaks: `git checkout` this file, then read\n"
        "// scripts/make_wrapper_split_safe.py for the assumed convention.\n\n"
    )
    out = marker + out
    return out, warnings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('files', nargs='+', type=Path,
                    help='wrapper .cu files to convert in place')
    ap.add_argument('--dry-run', action='store_true',
                    help='print what would change without writing')
    args = ap.parse_args()

    rc = 0
    for path in args.files:
        if not path.exists():
            print(f"  {path}: NOT FOUND", file=sys.stderr)
            rc = 1
            continue

        original = path.read_text()
        # Look up matching header.
        header_path = path.with_suffix('.h')
        header_text = header_path.read_text() if header_path.exists() else None
        new_text, warnings = transform(original, header_text)

        if new_text == original:
            print(f"  {path}: no changes (already split-safe or skipped)")
            for w in warnings:
                print(f"    NOTE: {w}")
            continue

        if args.dry_run:
            print(f"  {path}: WOULD modify {len(new_text) - len(original):+d} bytes")
        else:
            path.write_text(new_text)
            print(f"  {path}: converted")
        for w in warnings:
            print(f"    WARN: {w}")
    return rc


if __name__ == '__main__':
    sys.exit(main())
