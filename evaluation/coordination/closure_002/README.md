# Latest MA-IDS experiment summaries (closure 002)

These files reproduce the numerical summary of **user-supplied WSL terminal output**. They are not copies of the raw machine-generated reports and do not include the 2,500 saved decisions or hashes.

- Source-native rerun: `synthetic_five_original_random_002`, five checkpoints, 500 predictions each, alerts `358, 3, 98, 29, 3` (491 alerts total).
- Separate randomized-pairing quick check: collaboration ON 1 alert, OFF 144 alerts; **different policy** from the final four-rule study.
- Final four-rule closure: `final_synthetic_evaluation_002`, 200 scripted scenarios, alerts `149, 156, 31, 0` for isolated, any, two-of-five and three-of-five. Status `PASS_SOFTWARE_INTEGRATION_NO_DETECTION_EFFICACY_CLAIM`.
- OpTC full build 338,159 views, selected-date subset 338,129 views; no compatible original-five OpTC checkpoint inference.

**Evidence limit:** The five frozen models process different cybersecurity datasets. No verified same-incident ground truth exists for the synthetic vote assignments. Accordingly, no valid F1, FPR or real detection latency follows from these 200 cases.

To make these results independently reproducible, copy the original WSL JSON, CSV and vote JSONL files from the cited run folders into the appropriate local archive, record SHA-256 digests, and re-run the scripts with the original checkpoints and datasets. Do not overwrite the source reports with this transcription.
