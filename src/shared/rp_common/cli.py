"""Command-line arguments shared by the pipeline stages (lecture pattern: `python -m <stage>.main --snapshot-id ...`).

    python -m preprocessing.main --snapshot-id 20261023T064636Z-158194

--snapshot-id is the command-line form of the SNAPSHOT_ID environment variable that docker compose uses: it pins the
exact data version a stage reads and writes. Unknown arguments are ignored, so a stage still runs with none.
"""
from __future__ import annotations

import argparse
import os


def apply_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--snapshot-id", default="", help="pin the data snapshot (same as SNAPSHOT_ID=...)")
    args, _ = p.parse_known_args(argv)
    if args.snapshot_id.strip():
        os.environ["SNAPSHOT_ID"] = args.snapshot_id.strip()
    return args
