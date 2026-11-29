# MA-IDS — MACS999 Thesis Submission

MA-IDS (Multi-Agent Intrusion Detection System) is a master's thesis prototype for privacy-preserving intrusion detection and threat hunting. It uses five specialist agents to analyse different types of security telemetry.

The thesis evaluates three parts of the system: how each agent detects suspicious activity, how agents coordinate their alerts to support threat hunting, and how compatible models or detection heads can be trained through federated learning. The coordination experiments examine how recorded alerts can be linked to reconstruct incident evidence.

## Specialist agents

| Agent | Telemetry | Model | Original dataset |
| --- | --- | --- | --- |
| Traffic Monitor | Network flows | Deep Q-Network (DQN) | UNSW-NB15 |
| Behaviour Analyst | User activity | Proximal Policy Optimization (PPO) | CMU CERT r4.2 |
| Privilege Escalation | System calls | Soft Actor-Critic (SAC) | ADFA-LD |
| File Integrity | Windows events | Deep Q-Network (DQN) | SILRAD |
| Lateral Movement | Authentication relationships | Graph Attention Network (GAT) with an actor–critic model | LANL |

## Experiment environment and evidence

The thesis experiments were run locally on a virtual machine. This repository contains the implementation, evaluation scripts, and archived results.

The [evidence index](evaluation/README.md) describes what each report covers and the inputs used. The [reproduction guide](docs/reproduction.md) explains how to run the included checks and identifies the datasets, model checkpoints, preprocessing files, and local configuration needed to reproduce the original experiments.

## Run the submission checks

From the repository root, use Python 3.12 to install pytest and run the offline tests and evidence checks.

```bash
python -m pip install 'pytest>=8,<10'
python -m pytest -q
python scripts/verify_release_consistency.py
```

## Run the coordination demo

The demo uses scripted specialist decisions to show how MA-IDS routes alerts and links related evidence into incidents.

```bash
python scripts/run_maids_synthetic_multistage_e2e_v1.py \
  --scripted --seeds 42 43 44 45 46 --repeats 10 \
  --output results/submission_demo
```

## Repository contents

| Path | Contents |
| --- | --- |
| [ma_ids/](ma_ids/) | Specialist agents, dataset adapters, alert coordination, and federation |
| [scripts/](scripts/) | Training, replay, analysis, and evidence validation |
| [config/](config/) | Default settings and local input templates |
| [evaluation/](evaluation/) | Archived results, evaluation summaries, and evidence checksums |
| [tests/](tests/) | Offline tests for coordination, replay, and evidence reporting |
| [docs/](docs/) | Instructions for reproducing the experiments |
