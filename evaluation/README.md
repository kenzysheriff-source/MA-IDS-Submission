# Thesis evidence

| Study | Included evidence | Interpretation |
| --- | --- | --- |
| Original five specialists | [Paired specialist reports](specialists/) | Source-specific results for the included RL and comparison runs. Review each study's split and label conventions. |
| Synthetic voting | [Closure 002](coordination/closure_002/) | Transcribed original native inference and 200 scripted voting scenarios. Voting policies produced 149, 156, 31 and 0 alerts. |
| Multi-stage coordination | [Coordination notes](coordination/study_notes.md) | Source-native decisions were sampled into synthetic timelines. The reported ON/OFF comparison covers alert preservation and association, with separate denominators from closure 002. |
| Cross-site routing and historical retrieval | [Routing fixture](coordination/cross_site_demo.json) and [offline hunting report](coordination/offline_hunting_report.json) | Logical-site routing and offline evaluation using recorded inputs. |
| Federated versus centralized | [UNSW saved report](federation/unsw_centralized_dnn_report.json) and [update-noise sweep](federation/unsw_dp_sweep.json) | The centralized DNN performed better in the strongest UNSW comparison. Model and operating-point differences limit attribution to federation. |
| Federated robustness | [Five-seed report and metrics](federation/robustness/) | Archived update-corruption study comparing FedAvg, coordinate-wise median and trimmed mean. |
| AIT-LDS adaptation | [Six-run summary](adaptation/ait_lds_prequential_summary.json) and [counterfactual notes](adaptation/ait_lds_counterfactual.json) | Exploratory frozen-versus-adaptive evaluation with delayed labels. Per-window traces are omitted. |

[Provenance](provenance.json) records original paths and SHA-256 digests. The release digests in [SHA256SUMS](SHA256SUMS) cover the included evidence files. Where needed, personal local directory prefixes were redacted. Recorded metric values were preserved.
