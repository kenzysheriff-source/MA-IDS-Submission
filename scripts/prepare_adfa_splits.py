
"""Build a reproducible, leakage-audited ADFA-LD trace split.

Python standard library only.
Run this once before model training.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path("data/ADFA-LD/ADFA-LD")
DEFAULT_OUT = Path("data/processed/adfa_ld_frozen")
SPLIT_SEED = 42


def read_trace(path):
    try:
        return tuple(
            int(token)
            for token in path.read_text(
                encoding="utf-8", errors="replace"
            ).split()
        )
    except ValueError as exc:
        raise ValueError(
            f"Non-numeric syscall in {path}"
        ) from exc


def fingerprint(sequence):
    # Hash normalized syscall values, not filenames or whitespace.
    payload = ",".join(map(str, sequence)).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def collect(root):
    inventory = []

    sources = [
        ("Training_Data_Master", 0, "Normal", "normal_train"),
        ("Validation_Data_Master", 0, "Normal", "normal_holdout"),
    ]

    for dirname, label, category, origin in sources:
        directory = root / dirname
        if not directory.is_dir():
            raise FileNotFoundError(directory)

        for path in sorted(directory.rglob("*.txt")):
            if "Zone.Identifier" in str(path):
                continue
            seq = read_trace(path)
            inventory.append({
                "path": str(path),
                "label": label,
                "category": category,
                "origin": origin,
                "scenario": "",
                "length": len(seq),
                "hash": fingerprint(seq),
                "status": "pending",
                "reason": "",
            })

    attack_root = root / "Attack_Data_Master"
    if not attack_root.is_dir():
        raise FileNotFoundError(attack_root)

    for scenario in sorted(attack_root.iterdir()):
        if not scenario.is_dir():
            continue

        category = scenario.name.rsplit("_", 1)[0]

        for path in sorted(scenario.rglob("*.txt")):
            if "Zone.Identifier" in str(path):
                continue

            seq = read_trace(path)
            inventory.append({
                "path": str(path),
                "label": 1,
                "category": category,
                "origin": "attack",
                "scenario": scenario.name,
                "length": len(seq),
                "hash": fingerprint(seq),
                "status": "pending",
                "reason": "",
            })

    if not inventory:
        raise RuntimeError("No syscall traces found")

    return inventory


def deduplicate(inventory):
    """Resolve duplicate-content groups BEFORE assigning splits."""
    by_hash = defaultdict(list)
    for row in inventory:
        by_hash[row["hash"]].append(row)

    priority = {
        "normal_train": 0,
        "normal_holdout": 1,
        "attack": 2,
    }

    kept = []

    for digest, rows in sorted(by_hash.items()):
        labels = {r["label"] for r in rows}
        categories = {r["category"] for r in rows}

        # Never silently choose a label for ambiguous content.
        if len(labels) > 1:
            for row in rows:
                row["status"] = "excluded"
                row["reason"] = "conflicting_binary_labels"
            continue

        # Different attack types sharing identical traces have
        # ambiguous category attribution. Exclude that group.
        if len(categories) > 1:
            for row in rows:
                row["status"] = "excluded"
                row["reason"] = "conflicting_attack_categories"
            continue

        ordered = sorted(
            rows,
            key=lambda r: (
                priority[r["origin"]],
                r["path"],
            ),
        )

        canonical = ordered[0]
        canonical["status"] = "kept"
        canonical["reason"] = "canonical_unique_content"
        kept.append(canonical)

        for duplicate in ordered[1:]:
            duplicate["status"] = "excluded"
            duplicate["reason"] = (
                "exact_duplicate_of:" + canonical["path"]
            )

    return kept


def assign_splits(kept, seed):
    """Keep full attack scenarios intact when splitting."""
    rng = np.random.default_rng(seed)
    groups = {"train": [], "val": [], "test": []}

    train_normal = [
        r for r in kept if r["origin"] == "normal_train"
    ]
    heldout_normal = [
        r for r in kept if r["origin"] == "normal_holdout"
    ]

    if not train_normal or len(heldout_normal) < 2:
        raise RuntimeError(
            "Not enough retained normal traces to form splits"
        )

    # Original normal training partition remains training only.
    groups["train"].extend(train_normal)

    # Original normal validation partition is divided
    # into separate validation and test trace groups.
    heldout_normal.sort(key=lambda r: r["path"])
    rng.shuffle(heldout_normal)
    midpoint = len(heldout_normal) // 2

    groups["val"].extend(heldout_normal[:midpoint])
    groups["test"].extend(heldout_normal[midpoint:])

    by_category = defaultdict(lambda: defaultdict(list))

    for row in kept:
        if row["origin"] == "attack":
            by_category[row["category"]][row["scenario"]].append(row)

    if not by_category:
        raise RuntimeError("No usable attack traces remain")

    for category, scenarios in sorted(by_category.items()):
        scenario_names = sorted(scenarios.keys())
        rng.shuffle(scenario_names)

        n = len(scenario_names)
        if n < 3:
            raise RuntimeError(
                f"{category}: only {n} nonempty scenarios remain; "
                "cannot create train/val/test scenario splits"
            )

        n_train = max(1, int(0.7 * n))
        n_val = max(1, int(0.1 * n))

        if n_train + n_val >= n:
            n_train, n_val = n - 2, 1

        partitions = {
            "train": scenario_names[:n_train],
            "val": scenario_names[
                n_train:n_train + n_val
            ],
            "test": scenario_names[n_train + n_val:],
        }

        print(f"\n{category}:")
        for split, names in partitions.items():
            print(f"  {split}: {names}")
            for name in names:
                groups[split].extend(scenarios[name])

    for split, rows in groups.items():
        for row in rows:
            row["split"] = split

    return groups


def validate(groups):
    hashes = {}
    paths = {}
    scenarios = {}

    for split, rows in groups.items():
        for row in rows:
            digest = row["hash"]
            path = row["path"]

            if digest in hashes:
                raise RuntimeError(
                    f"Duplicate content across retained records: "
                    f"{hashes[digest]} and {path}"
                )

            hashes[digest] = path
            paths[path] = split

            if row["origin"] == "attack":
                key = row["scenario"]
                prior = scenarios.get(key)
                if prior is not None and prior != split:
                    raise RuntimeError(
                        f"Scenario {key} crosses splits"
                    )
                scenarios[key] = split

    for split, rows in groups.items():
        if not rows:
            raise RuntimeError(f"Empty partition: {split}")

        labels = {r["label"] for r in rows}
        if labels != {0, 1}:
            raise RuntimeError(
                f"{split} does not contain both classes"
            )

        usable = [
            r for r in rows if r["length"] >= 30
        ]
        if not usable or {r["label"] for r in usable} != {0, 1}:
            raise RuntimeError(
                f"{split} lacks usable 30-call windows "
                "from both classes"
            )

    print("\nLeakage validation: PASSED")


def write_csv(path, records):
    columns = [
        "path", "label", "category", "origin",
        "scenario", "length", "hash", "status",
        "reason", "split",
    ]

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(records)


def prepare(root, out, seed=42):
    if not root.is_dir():
        raise FileNotFoundError(root)

    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "split_manifest.json"

    # Reuse the frozen split, including across model seeds.
    if manifest_path.exists():
        print("Loading existing frozen split:", manifest_path)
        payload = json.loads(manifest_path.read_text())

        if payload["split_seed"] != seed:
            raise RuntimeError(
                "A split already exists with another seed. "
                "Keep the fixed split seed for model comparisons."
            )

        if payload["dataset_root"] != str(root.resolve()):
            raise RuntimeError(
                "Frozen split belongs to a different dataset root"
            )

        groups = {}
        for split, rows in payload["groups"].items():
            groups[split] = rows

            for row in rows:
                path = Path(row["path"])
                if not path.is_file():
                    raise FileNotFoundError(path)
                actual = fingerprint(read_trace(path))
                if actual != row["hash"]:
                    raise RuntimeError(
                        f"Source file changed: {path}"
                    )

        validate(groups)
        return groups

    inventory = collect(root)
    kept = deduplicate(inventory)
    groups = assign_splits(kept, seed)
    validate(groups)

    write_csv(out / "trace_inventory.csv", inventory)
    write_csv(
        out / "excluded_traces.csv",
        [r for r in inventory if r["status"] == "excluded"],
    )

    summary = {
        "raw_files": len(inventory),
        "retained_unique_traces": len(kept),
        "excluded_files": len(inventory) - len(kept),
        "exclusion_reasons": dict(Counter(
            r["reason"] for r in inventory
            if r["status"] == "excluded"
            and not r["reason"].startswith("exact_duplicate_of:")
        )),
        "duplicate_file_count": sum(
            r["reason"].startswith("exact_duplicate_of:")
            for r in inventory
        ),
        "splits": {},
    }

    for split, rows in groups.items():
        summary["splits"][split] = {
            "traces": len(rows),
            "normal": sum(r["label"] == 0 for r in rows),
            "attack": sum(r["label"] == 1 for r in rows),
            "categories": dict(Counter(
                r["category"] for r in rows
            )),
        }

    (out / "audit_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    manifest = {
        "split_seed": seed,
        "dataset_root": str(root.resolve()),
        "groups": groups,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print("\n=== Audit summary ===")
    print(json.dumps(summary, indent=2))
    print("\nFrozen manifest:", manifest_path)

    return groups


def prepare_split_groups(
    root=DEFAULT_ROOT,
    split_seed=SPLIT_SEED,
    out=DEFAULT_OUT,
):
    root = Path(root).resolve()
    out = Path(out)
    records = prepare(root, out, split_seed)

    # Return the original tuple structure expected by
    # train_privilege_sac_ngram.py.
    return {
        split: [
            (
                Path(row["path"]),
                int(row["label"]),
                row["category"],
            )
            for row in rows
        ]
        for split, rows in records.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    prepare_split_groups(
        root=args.root,
        out=args.out,
        split_seed=args.seed,
    )
