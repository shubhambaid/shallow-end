"""Fail the site build if a number in the prose has no source row, or does not match it.

    python3 scripts/check_site_numbers.py site/dist/index.html

1. Every <span class="n" data-src=...> (made by site/src/lib/num.js) names its source rows: a CSV under results/ and a
   0-based data row and column, or a JSON file under results/ and a key path. The value is recomputed here from those
   files with the span's operation and checked against the printed text (to the printed precision).
2. Every other digit in the page's prose (main, minus tables, code, charts, the footer and build metadata) must be
   part of a phrase on the static allowlist below (a resolution, a precision name, a recipe name, a definition).
Standard library only, so it runs anywhere the site builds.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Static phrases that contain digits but are not results. Each is a regex; anything matching is removed before the
# remaining prose is searched for digits.
ALLOW = [
    r"\b(?:FP|fp|bf|int)(?:8|16|32)\b",                      # precision names
    r"\b(?:lin|pal|w)\d+(?:g\d+|b\d+)?(?:mx)?(?=[\s:,.;)]|$)",  # recipe names (lin8, pal6g16, w8g32, lin4b32)
    r"\b[2-8]-bit\b", r"\b[2-8] bits?\b", r"\b\d+ bits per weight\b",  # bit widths named as methods
    r"\bgroups? of (?:16|32|64)(?: or 32)?\b", r"\bblocks of 32\b", r"\bper group of 16 channels\b",
    r"\b2n values\b",                                        # 2^n palette entries
    r"iBims-1", r"\bDINOv3\b", r"\bM4 Pro\b", r"\b24 GB\b", r"\bNovember 2026\b",
    r"\b640x480\b", r"δ1", r"δ<1\.01",
    r"within 25% of the truth", r"upper 95% bound", r"95% confidence",
    r"\b(?:4|16) frames\b", r"cave_2", r"sleeping_1", r"2026-12-0[1-3](?=:)",  # window lengths named as methods; scene names
    r"Depth Pro 2\b", r"\bmore than 5%", r"\b[Rr]ound [12]\b", r"\bsection [1-9]\b",  # names, a stated threshold, cross-references
]
SKIP_TAGS = {"table", "pre", "code", "svg", "script", "style", "footer", "details"}


def fmt_ok(text: str, value: float, fmt: str) -> bool:
    """The printed text is the value at the printed precision (half a unit of the last printed digit)."""
    if fmt == "sci1":
        shown = float(text)
        return math.isclose(shown, float(f"{value:.1e}"), rel_tol=1e-9) or abs(shown - value) <= 0.05 * 10 ** math.floor(math.log10(abs(value)))
    m = re.fullmatch(r"(-?\d+(?:\.(\d+))?)(%| MiB| ms|M)?", text)
    if not m:
        return False
    shown, decimals = float(m[1]), len(m[2] or "")
    scale = {"pct0": 100, "pct1": 100, "pct2": 100, "pts0": 100, "pts1": 100, "pts2": 100, "mib": 1 / 2**20,
             "mega": 1e-6, "mega1": 1e-6}.get(fmt, 1)
    return abs(shown - value * scale) <= 0.5 * 10 ** -decimals + 1e-9


_csv: dict[str, list[dict]] = {}
_json: dict[str, dict] = {}


def value_of(ref: dict) -> float:
    f = ref["f"]
    if "i" in ref:
        if f not in _csv:
            with (RESULTS / f).open(newline="") as fh:
                _csv[f] = list(csv.DictReader(fh))
        row = _csv[f][ref["i"]]
        return 1.0 if ref.get("c") is None else float(row[ref["c"]])
    if f not in _json:
        _json[f] = json.loads((RESULTS / f).read_text())
    o = _json[f]
    if not ref["p"]:
        return 1.0
    for k in ref["p"]:
        o = o[k]
    return float(o)


OPS = {"v": lambda a: a[0], "max": max, "min": min, "diff": lambda a: a[0] - a[1], "ratio": lambda a: a[0] / a[1],
       "speedup": lambda a: 1 - a[0] / a[1], "count": len, "share": lambda a: sum(a[:-1]) / a[-1]}


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool]] = []  # (tag, skipping)
        self.in_main = False
        self.spans: list[dict] = []
        self.cur: dict | None = None
        self.prose: list[str] = []

    def skipping(self) -> bool:
        return any(s for _, s in self.stack)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "main":
            self.in_main = True
        cls = (a.get("class") or "").split()
        skip = tag in SKIP_TAGS or "meta" in cls or "num" in cls  # "num": section markers
        if tag == "span" and "n" in cls and "data-src" in a:
            self.cur = {"src": json.loads(a["data-src"]), "text": ""}
            skip = True
        if tag not in {"br", "img", "meta", "link", "input", "source", "hr", "wbr"}:
            self.stack.append((tag, skip))

    def handle_endtag(self, tag):
        if tag == "main":
            self.in_main = False
        while self.stack:
            t, _ = self.stack.pop()
            if t == tag:
                break
        if tag == "span" and self.cur is not None and not any(t == "span" and s for t, s in self.stack):
            self.spans.append(self.cur)
            self.cur = None
            self.prose.append(" ")

    def handle_data(self, data):
        if self.cur is not None:
            self.cur["text"] += data
        elif self.in_main and not self.skipping():
            self.prose.append(data)


def main() -> int:
    page = Page()
    page.feed(Path(sys.argv[1]).read_text())
    errors = []
    for s in page.spans:
        src, text = s["src"], s["text"].strip()
        try:
            value = OPS[src["op"]]([value_of(r) for r in src["refs"]])
        except Exception as e:  # noqa: BLE001 - any failure to find the source is a build error
            errors.append(f"{text!r}: source not found ({e}): {src}")
            continue
        if not fmt_ok(text, value, src["fmt"]):
            errors.append(f"{text!r}: recomputed {value!r} ({src['op']}, {src['fmt']}) from {src['refs'][:3]}")
    prose = re.sub(r"\s+", " ", "".join(page.prose))
    stripped = prose
    for pat in ALLOW:
        stripped = re.sub(pat, " ", stripped)
    for m in re.finditer(r"\d", stripped):
        errors.append(f"unsourced digit in prose: ...{stripped[max(0, m.start() - 60):m.end() + 40]}...")
    print(f"check_site_numbers: {len(page.spans)} sourced numbers checked, {len(errors)} problems")
    for e in errors[:60]:
        print("  ", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
