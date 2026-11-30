"""Scrub per-user home and temp paths from result JSON files in place (text only; no number changes).

Applies shallowend.provenance.scrub, which write_result also applies to every new file. Idempotent.
    python scripts/scrub_results.py [results/]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shallowend.provenance import scrub  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results")
changed = 0
for f in sorted(root.rglob("*.json")):
    text = f.read_text()
    new = scrub(text)
    if new != text:
        f.write_text(new)
        changed += 1
        print("scrubbed", f)
print(changed, "files changed")
