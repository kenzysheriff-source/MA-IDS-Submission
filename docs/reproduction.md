# Reproduction guide

Run the commands from the repository root. The README smoke test needs only Python and pytest. Full model inference and training additionally require a compatible environment with `requirements.txt`, the appropriate source datasets and the original trusted checkpoints and preprocessing artifacts. Use `config/default.yaml` for settings and keep machine-specific paths and outputs local.

## Verify the archived federation comparison

```bash
python scripts/maids_final_scoped_fl_evidence_v1.py \
  --central-report evaluation/federation/unsw_centralized_dnn_report.json \
  --dp-report evaluation/federation/unsw_dp_sweep.json \
  --output results/submission_federation_audit.json
```

This script checks saved-result arithmetic and writes a new report. Choose a fresh output path on each run. The centralized DNN and federated DQN used different objectives and operating points. The comparison establishes the ordering in that evaluation, while the same-source detector-head comparisons address the matched local-versus-federated question separately. The included noise sweep documents its own update-noise settings and limitations.

## Run the original five specialist models

Obtain the original UNSW-NB15, CERT r4.2, ADFA-LD, SILRAD and LANL inputs through their respective dataset providers. Restore the original per-specialist checkpoints and the matching encoders or scalers from the research archive. Inspect the input names and overrides with:

```bash
python scripts/run_ma_ids_all_five_native_v2.py --help
```

Copy `config/native_inputs.template.json` to `config/native_inputs.local.json` and adjust the paths to your local files. Then run the historical closure replay:

```bash
python scripts/run_ma_ids_all_five_native_v2.py \
  --paths-json config/native_inputs.local.json \
  --max-records 500 --sampling random --sample-seed 42 \
  --output results/native_checkpoint_outputs

python scripts/run_final_original_five_synthetic_closure_v1.py \
  --native-dir results/native_checkpoint_outputs \
  --output results/source_native_closure
```

The final 350-case coordination study used a different lineage. It starts with the archived native-score manifest, source report, checkpoints and encoders. Run `scripts/run_maids_synthetic_multistage_phase6_v1.py` with `--root` and `--central-report` pointing to those restored inputs, then run the correlation ablation and independent-coverage audit:

```bash
python scripts/run_maids_correlation_ambiguity_ablation_v1.py \
  --input results/synthetic_multistage_native_v2 \
  --output results/association_ablation

python scripts/maids_final_independent_collaboration_claim_v1.py \
  --native results/synthetic_multistage_native_v2 \
  --correlation results/association_ablation/summary.json \
  --output results/independent_collaboration_audit.json
```

These native-score commands require separately retained research artifacts. The scripted demonstration can be reproduced directly from the checkout. The saved evidence documents the scope of each historical study.
