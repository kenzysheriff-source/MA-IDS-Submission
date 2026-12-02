# MA-IDS thesis demonstration

An examiner-facing dashboard that explains each thesis experiment and shows its
results directly from the repository's evidence files.

```bash
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/app.py --server.address 127.0.0.1
```

## What it contains

| Page | Purpose |
|---|---|
| Overview | Central question, architecture, the five specialists, experiment map, evidence classes |
| Evidence integrity | SHA-256 of every evidence file checked against `evaluation/SHA256SUMS` and `docs/FINAL_V16_EVIDENCE.md`, including the V16 report chain |
| E1–E11 | One page per experiment: question and design, interactive results, interpretation and limitations, provenance |
| Research-question answers | Thesis Tables 5.2 and 5.3 with the supporting findings recomputed |
| Live coordination console | Runs the repository coordinator and association rules step by step |
| Additional research evaluations | Thesis results whose source reports are not in this repository, labelled as such |

## No invented results

- `demo/evidence.py` is the only place results are read. Each file is hashed and
  compared with its recorded digest before use; a mismatch stops the page.
- `demo/experiments.py` holds no result values. Findings are sentences computed
  from `evidence.py`; design and limitation text restates the thesis method or is
  read from the reports' own `limitations` fields.
- Thesis-only values (Tables 4.2 comparator column, 4.6, 4.13) are kept in one
  dictionary, `THESIS_ONLY`, and always shown with a "no source file" badge.
- The live console defaults to archived frozen native scores if `MAIDS_RESULTS_DIR`
  points to the original archive and all ten file digests, archived totals and E10
  link counts match. Otherwise it offers a clearly labelled illustrative simulation
  using `scripted_pools()` mock decisions. Neither mode runs new detector inference.

## Experiment guide

`docs/DEMO_EXPERIMENT_GUIDE.md` is generated from the same code:

```bash
python demo/build_experiment_guide.py
```

`tests/test_demo_evidence.py` checks that every file verifies, that key values
match the thesis, and that a tampered file is rejected.
