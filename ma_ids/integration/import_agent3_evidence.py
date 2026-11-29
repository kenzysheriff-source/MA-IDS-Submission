"""Import previously scored ADFA-LD SAC evidence.

No inference, retraining, timestamps, probabilities, or
cross-dataset incident relationships are manufactured.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def load_agent3_evidence(path, expected_site=None):
    evidence = []
    seen = set()

    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue

            row = json.loads(line)

            if row.get("agent") != "privilege_escalation":
                raise ValueError(f"Line {line_number}: unexpected agent")

            if row.get("dataset_id") != "adfa_ld":
                raise ValueError(f"Line {line_number}: unexpected dataset")

            if row.get("status") != "scored":
                continue

            site = row.get("site_id")
            event_id = row.get("event_id")

            if not isinstance(site, str) or not site:
                raise ValueError(f"Line {line_number}: missing site")

            if not isinstance(event_id, str) or not event_id:
                raise ValueError(f"Line {line_number}: missing event ID")

            if expected_site and site != expected_site:
                raise ValueError(
                    f"Line {line_number}: site mismatch: {site}"
                )

            if type(row.get("decision")) is not int:
                raise ValueError(
                    f"Line {line_number}: decision must be integer"
                )

            decision = row["decision"]

            if decision not in (0, 1):
                raise ValueError(
                    f"Line {line_number}: invalid decision"
                )

            score = float(row["score"])
            threshold = float(row["threshold"])

            if not math.isfinite(score) or not math.isfinite(threshold):
                raise ValueError(
                    f"Line {line_number}: non-finite SAC value"
                )

            if row.get("score_kind") != (
                "sac_deterministic_action_max_window"
            ):
                raise ValueError(
                    f"Line {line_number}: unexpected score semantics"
                )

            key = (site, row["dataset_id"], event_id)

            if key in seen:
                raise ValueError(
                    f"Line {line_number}: duplicate event {key}"
                )

            seen.add(key)

            evidence.append({
                "site_id": site,
                "dataset_id": "adfa_ld",
                "event_id": event_id,
                "agent": "privilege_escalation",
                "algorithm": row.get("algorithm", "SAC"),
                "model_version": row.get("model_version"),
                "decision": decision,
                "score": score,
                "score_kind": row["score_kind"],
                "threshold": threshold,
                "status": "scored",
                "evidence_origin": "previous_native_inference",
                "timestamp": None,
                "timestamp_status": "not_provided",
                "normalized_risk": None,
                "verified_event_alignment": False,
                "ground_truth_included": False,
            })

    return evidence


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=(
            "results/site_runtime/adfa_replay_site_0/"
            "agent3/standardized_evidence.jsonl"
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "results/integration/"
            "agent3_imported_evidence.jsonl"
        ),
    )

    parser.add_argument(
        "--site-id",
        default="adfa_replay_site_0",
    )

    args = parser.parse_args()

    rows = load_agent3_evidence(
        args.input,
        expected_site=args.site_id,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")

    counts = Counter(row["decision"] for row in rows)

    print("Agent 3 evidence imported successfully")
    print("Site:", args.site_id)
    print("Total scored traces:", len(rows))
    print("Alerts:", counts[1])
    print("Non-alerts:", counts[0])
    print("Output:", output)
    print("Model inference rerun: No")
    print("Federated context generated: No")


if __name__ == "__main__":
    main()
