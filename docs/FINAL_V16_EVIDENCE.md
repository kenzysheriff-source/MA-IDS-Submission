# Final V16 evidence — 2 December 2026

The final offline run used `scripts/run_maids_final_end_to_end_v1.py` (96abc1e) and reproduced the five historical arms before adding a matched central joint head and three Gaussian site-noise arms. Original policies remained frozen. All nine arms used the same 350 constructed episodes (300 attack/decoy, 50 benign).

| Arm | Native binary accuracy (%) | Episode accuracy (%) | Alerts | Basic links correct/incorrect | Strict links correct/incorrect |
|---|---:|---:|---:|---:|---:|
| Original RL | 89.18 | 85.43 | 449 | 120/44 | 85/9 |
| Isolated head | 81.31 | 82.00 | 408 | 105/37 | 73/5 |
| FedAvg head | 80.09 | 82.57 | 404 | 107/37 | 75/5 |
| Matched isolated | 81.36 | 82.00 | 407 | 104/36 | 73/5 |
| Personalised FL | 80.44 | 82.86 | 407 | 107/36 | 76/5 |
| Central joint | 80.09 | 82.57 | 404 | 107/37 | 75/5 |
| Noise target epsilon 1 | 72.50 | 14.29 | 0 | 0/0 | 0/0 |
| Noise target epsilon 3 | 75.19 | 78.57 | 312 | 57/20 | 39/2 |
| Noise target epsilon 8 | 82.39 | 86.86 | 447 | 114/42 | 80/8 |

Native binary metrics pool 11,340 records from UNSW, ADFA and SILRAD; CERT and LANL are positive-unlabelled and excluded from binary accuracy. All five roles participate in head training. Central and non-private FedAvg outputs match in this specific one-step weighted-gradient configuration. No formal equivalence or universal superiority follows. Strict linking preserves each arm's alerts, not the original RL alerts across different arms. Zero alerts implies undefined link precision. Noise target epsilon 1 has zero recall and F1. Epsilon 8 is within +/-3 percentage points of central native accuracy (+2.30 pp), but not constructed episode accuracy (+4.29 pp). One noise draw per setting; no formal utility inference or audited DP release. Site replacement, fixed public weights, clip 2, delta 1e-5, 80 rounds, trusted aggregator. Context, thresholds and metrics outside the accounting; no secure aggregation in this experiment. Five paired scenario seeds and reused source records limit inference.

## Archived evidence

Final local report: `results/final_end_to_end_v1/report.json`
SHA-256: `3cae892851a409a9e0e53bf3ea08460906cfa38282d225e56f15cebe4a166fe4`
Prior integrated report SHA-256: `2f4cefaab3efb07c0d21c7b55920cacb4546f238f1d3ab058ea1ba4a7da5a034`

The full local reports must be archived separately; this summary is not a substitute for the original bytes. The final noise outcomes should be preserved rather than rerun for favourable results. No live deployment or verified five-modality real-world incident benchmark.
