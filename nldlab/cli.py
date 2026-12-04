"""Command line: run a training or analysis job from a JSON config.

    python -m nldlab.cli train  config.json [--job runs/jobs/<name>] [--root runs]
    python -m nldlab.cli analyse config.json [--job ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nldlab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["train", "analyse", "system_analysis", "firstlook", "ai_look", "crosscheck", "autocheck", "explore",
                                       "experiment", "kuptsov"])
    ap.add_argument("config", help="JSON config file")
    ap.add_argument("--job", help="job folder (default runs/jobs/<kind>_<time>)")
    ap.add_argument("--root", default="runs", help="registry folder")
    args = ap.parse_args(argv)
    from .jobs import run_job
    cfg = json.loads(Path(args.config).read_text())
    job = args.job or str(Path(args.root) / "jobs" / f"{args.kind}_{int(time.time())}")
    return run_job(args.kind, cfg, job, args.root)


if __name__ == "__main__":
    sys.exit(main())
