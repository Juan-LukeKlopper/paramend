#!/usr/bin/env python3
"""Check every local link in every admitted document against the candidate itself.

The candidate is the set of files actually shipped, so a link into an excluded or
non-existent path is a real dead link even if it resolved in the working tree. This
script takes the candidate/product root and scans every shipped Markdown document,
built HTML page and stylesheet (there is no hardcoded directory list). Markdown
links, HTML `href`/`src`/`srcset`/`poster`/`action` attributes and CSS `url(...)`
references are checked. A link that escapes the root, is absolute, is a symlink, or
points at a missing path fails.

Usage:
    check_candidate_links.py <candidate-root>
    check_candidate_links.py --root <candidate-root>

Exit: 0 every local link resolves inside the candidate, 1 broken/escaping link,
2 setup error.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys
from html.parser import HTMLParser
from urllib.parse import unquote

DOC_SUFFIXES = (".md", ".html", ".htm")
STYLESHEET_SUFFIXES = (".css",)
HTML_SUFFIXES = (".html", ".htm")
SKIP_DIRS = {".git", "target", "__pycache__", ".pytest_cache"}
INLINE_LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+[\"'][^)]*[\"'])?\s*\)")
REFERENCE_LINK = re.compile(r"^\s*\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)")
CSS_URL = re.compile(r"url\(\s*(['\"]?)([^)'\"\s]+)\1\s*\)", re.IGNORECASE)
EXTERNAL_PREFIXES = (
    "http://", "https://", "mailto:", "tel:", "data:", "javascript:",
)


class _HTMLLinkParser(HTMLParser):
    """Collect URL-bearing attributes from built HTML with source line numbers."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[int, str]] = []

    def _record(self, attrs) -> None:
        line, _ = self.getpos()
        for name, value in attrs:
            if not value:
                continue
            lowered = name.lower()
            if lowered in ("href", "src", "poster", "action"):
                self.links.append((line, value))
            elif lowered == "srcset":
                for item in value.split(","):
                    fields = item.strip().split()
                    if fields:
                        self.links.append((line, fields[0]))

    def handle_starttag(self, tag, attrs):
        self._record(attrs)

    def handle_startendtag(self, tag, attrs):
        self._record(attrs)


def iter_docs(root: pathlib.Path):
    docs = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        lower = rel.as_posix().lower()
        if lower.endswith(DOC_SUFFIXES) or lower.endswith(STYLESHEET_SUFFIXES):
            docs.append(path)
    return docs


def extract_links(text: str):
    """Yield (line_number, target) for Markdown links outside fenced code blocks."""
    in_fence = False
    fence_marker = ""
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence:
            continue
        for match in INLINE_LINK.finditer(line):
            yield lineno, match.group(1)
        ref = REFERENCE_LINK.match(line)
        if ref:
            yield lineno, ref.group(1)


def extract_html_links(text: str):
    """Yield (line_number, target) for URL attributes in built HTML."""
    parser = _HTMLLinkParser()
    try:
        parser.feed(text)
        parser.close()
    except Exception:  # malformed HTML still yields the attributes parsed so far
        pass
    yield from parser.links


def extract_stylesheet_links(text: str):
    """Yield (line_number, target) for CSS url(...) references."""
    for match in CSS_URL.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        yield line, match.group(2)


def extract_document_links(path: pathlib.Path, text: str):
    lower = path.suffix.lower()
    if lower in HTML_SUFFIXES:
        yield from extract_html_links(text)
    elif lower in STYLESHEET_SUFFIXES:
        yield from extract_stylesheet_links(text)
    else:
        yield from extract_links(text)


def check_links(root: pathlib.Path):
    root = root.resolve()
    docs = iter_docs(root)
    broken = []
    links_checked = 0
    for doc in docs:
        try:
            text = doc.read_text()
        except (UnicodeDecodeError, OSError) as error:
            broken.append(f"{doc.relative_to(root)}:0: unreadable document ({error})")
            continue
        for lineno, raw_target in extract_document_links(doc, text):
            target = raw_target.strip()
            if not target or target.startswith("#"):
                continue
            if target.lower().startswith(EXTERNAL_PREFIXES):
                continue
            target_path = unquote(target.split("#", 1)[0].split("?", 1)[0])
            if not target_path:
                continue
            links_checked += 1
            where = f"{doc.relative_to(root)}:{lineno}: {raw_target}"
            if target_path.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", target_path):
                broken.append(where + " (absolute path)")
                continue
            candidate = doc.parent / target_path
            try:
                resolved = candidate.resolve(strict=False)
            except (OSError, RuntimeError) as error:
                broken.append(where + f" (unresolvable: {error})")
                continue
            if not resolved.is_relative_to(root):
                broken.append(where + " (escapes candidate root)")
                continue
            if candidate.is_symlink():
                broken.append(where + " (symlink target)")
                continue
            if not resolved.exists():
                broken.append(where + " (missing)")
    return len(docs), links_checked, broken


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", help="candidate/product root")
    parser.add_argument("--root", help="candidate/product root")
    args = parser.parse_args()
    target = args.root or args.candidate
    root = pathlib.Path(target).resolve() if target else pathlib.Path(__file__).resolve().parents[1]
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    doc_count, link_count, broken = check_links(root)
    print(f"candidate root: {root}")
    print(f"scanned {doc_count} shipped documents, {link_count} local links")
    if broken:
        print(f"BROKEN LINKS: {len(broken)}")
        for item in broken:
            print("  " + item)
        print("RESULT: FAIL - a shipped document has a broken or escaping link", file=sys.stderr)
        return 1
    print("RESULT: PASS - every local link resolves inside the candidate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
