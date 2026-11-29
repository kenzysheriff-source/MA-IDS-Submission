#!/usr/bin/env python3
"""Run controlled MA-IDS multi-stage scenario experiments from repository root.

SCRIPTED CONTRACT: python scripts/run_maids_synthetic_multistage_e2e_v1.py --scripted --output results/synthetic_multistage_e2e
NATIVE EXPORT:     python scripts/run_maids_synthetic_multistage_e2e_v1.py --native-manifest path/to/manifest.json --output results/native_multistage_e2e

The native-export mode consumes prior executions of the *actual frozen model
checkpoints* on original source-native feature vectors. It verifies each local
checkpoint SHA-256, but DOES NOT independently run the models here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ma_ids.experiments.synthetic_multistage_e2e_v1 import run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scripted", action="store_true",
                      help="Construct explicitly scripted specialist outputs (software control only)")
    mode.add_argument("--native-manifest", type=Path,
                      help="JSON manifest of source-native frozen checkpoint prediction exports")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    if args.repeats < 1 or len(set(args.seeds)) != len(args.seeds):
        ap.error("repeats must be positive and seeds distinct")
    result = run(manifest=args.native_manifest, repeats=args.repeats,
                 seeds=args.seeds, output=args.output)
    print(json.dumps(result, indent=2))
    print("NOTE: Synthetic incident linkage is constructed, not real observed ground truth.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
