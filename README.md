# MA-IDS — MACS999 thesis submission

MA-IDS is a research prototype for intrusion detection across five telemetry sources. Each specialist scores its native inputs. The project evaluates three components independently: local specialist detection, coordination of recorded alerts, and federated training of compatible models or detector heads.

| Specialist | Original model | Native dataset |
| --- | --- | --- |
| Traffic Monitor | DQN | UNSW-NB15 |
| Behaviour Analyst | PPO | CMU CERT r4.2 |
| Privilege Escalation | SAC | ADFA-LD |
| File Integrity | DQN | SILRAD |
| Lateral Movement | GAT-conditioned actor–critic | LANL |

## Run the submission checks

From the repository root with Python 3.12:

```bash
python -m pip install 'pytest>=8,<10'
python -m pytest -q
python scripts/verify_release_consistency.py
```

Run the scripted coordination demo with generated decisions:

```bash
python scripts/run_maids_synthetic_multistage_e2e_v1.py \
  --scripted --seeds 42 43 44 45 46 --repeats 10 \
  --output results/submission_demo
```

The demo exercises routing, coordination and incident-association reporting using fictional inputs. The saved-report federation audit and the input requirements for model inference are in the [reproduction guide](docs/reproduction.md).

## Repository contents

| Path | Contents |
| --- | --- |
| [ma_ids/](ma_ids/) | Detector implementations, dataset adapters, coordination and federation |
| [scripts/](scripts/) | Training, replay, analysis and evidence validation entry points |
| [config/](config/) | Defaults and a portable local-input template |
| [evaluation/](evaluation/) | Archived metrics, summaries, checksums and source provenance |
| [tests/](tests/) | Offline tests for replay, evidence reporting and selected components |

This submission was prepared from `Thesis_code` commit `391e5d17f2a49f557d74c57666547be51ca0d335`. The [evidence index](evaluation/README.md) identifies each report's scope and historical inputs. Datasets, saved checkpoints, event-level traces and local configuration must be supplied separately for the relevant research runs.

Four missing data and model helpers, plus the archived replay reader, were recovered from source commit `8bc889c5b900f290ff3abeebc65fe92ab867ef36`. The earlier dashboard and its orchestration wrapper are outside the submission repository.
