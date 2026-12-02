"""Maintainer tool: file the contribution zips received by email and build the tables for the paper.

Save the email attachments (NLD-....zip) into contributions_inbox/, then run:

    python scripts/collect_contributions.py                     # inbox -> contributions_db/
    python scripts/collect_contributions.py INBOX --out DIR
    python scripts/collect_contributions.py --withdraw NLD-20261130-1a2b3c4d KEY

Outputs in contributions_db/: summary.md, contributions.csv, contributors.csv (the dataset's contributor list),
systems.csv, runs.csv, analyses.csv, rejected.csv, and bundles/ with every accepted zip.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nldlab.collect import collect, withdraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("inbox", nargs="?", default=str(ROOT / "contributions_inbox"))
ap.add_argument("--out", default=str(ROOT / "contributions_db"))
ap.add_argument("--withdraw", nargs=2, metavar=("CONTRIBUTION_ID", "KEY"))
a = ap.parse_args()

if a.withdraw:
    print(withdraw(a.out, *a.withdraw))
Path(a.inbox).mkdir(parents=True, exist_ok=True)
s = collect(a.inbox, a.out)
print((Path(a.out) / "summary.md").read_text(encoding="utf-8"))
print(f"Tables are in {a.out}")
