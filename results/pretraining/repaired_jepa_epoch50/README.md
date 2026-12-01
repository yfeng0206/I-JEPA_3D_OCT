# Repaired JEPA through epoch 50

The repaired RANDOM ancestor covers epochs 1–25. RANDOM, CENTROID and COVER share its epoch-25 checkpoint and continue for epochs 26–50. CENTROID is the `anatomical_prior` policy called ORACLE in older artifacts.

| Checkpoint | Training loss | Validation loss | Fixed-bank teacher rank | Validation ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Shared 25 | 0.1180 | 0.1208 | 32.73 | 85.9012% |
| RANDOM 50 | 0.1330 | 0.1400 | 33.28 | 86.1377% |
| CENTROID 50 | 0.1251 | 0.1358 | 34.27 | 86.5419% |
| COVER 50 | 0.1077 | 0.1172 | 25.03 | 85.2809% |

AUC uses a frozen EMA encoder, FP32 patch and slice mean pooling, and a seed-42 linear head with a 50-epoch fitting budget. Each head was fit on the same 6,000 Training volumes and selected on the same 1,000 Validation volumes. The Test split stayed closed for this evaluation.

Pretraining loss is Smooth L1 on the sampled masks and each checkpoint’s EMA targets. Fixed-bank rank uses 64 images. The during-training diversity plots use samples of 32 images. The pretraining optimizer schedule was configured for a 100-epoch horizon. All reported checkpoints and plotted training records here are through epoch 50.

## Figures

![Training and Validation loss through epoch 50](figures/01_pretraining_losses.png)

![Teacher diversity through epoch 50](figures/03_teacher_diversity.png)

| Figure | PNG | SVG |
| --- | --- | --- |
| Pretraining losses | [PNG](figures/01_pretraining_losses.png) | [SVG](figures/01_pretraining_losses.svg) |
| Branch losses, epochs 25–50 | [PNG](figures/02_branch_losses.png) | [SVG](figures/02_branch_losses.svg) |
| Teacher diversity during training | [PNG](figures/03_teacher_diversity.png) | [SVG](figures/03_teacher_diversity.svg) |
| Patch similarity and prediction agreement | [PNG](figures/04_patch_and_prediction_diagnostics.png) | [SVG](figures/04_patch_and_prediction_diagnostics.svg) |
| Delivered context and target geometry | [PNG](figures/05_delivered_masks.png) | [SVG](figures/05_delivered_masks.svg) |
| Optimization schedule | [PNG](figures/06_optimization_schedule.png) | [SVG](figures/06_optimization_schedule.svg) |
| Frozen Validation ROC-AUC | [PNG](figures/07_validation_auc.png) | [SVG](figures/07_validation_auc.svg) |
| Fixed-bank Validation diagnostics | [PNG](figures/08_fixed_bank_diagnostics.png) | [SVG](figures/08_fixed_bank_diagnostics.svg) |
| Linear probe fitting histories | [PNG](figures/09_linear_probe_histories.png) | [SVG](figures/09_linear_probe_histories.svg) |
| Training loss in evaluation mode, shared epochs 1–25 | [PNG](figures/10_training_eval_loss.png) | [SVG](figures/10_training_eval_loss.svg) |

## Data and verification

- [Pretraining epoch data](data/pretraining_epochs.csv) and [teacher and mask health by epoch](data/training_health_epochs.csv).
- [Sampled teacher and mask measurements](data/training_health_samples.csv) underpin the per-epoch medians and quartiles.
- [Checkpoint summary](data/checkpoint_summary.csv) and [linear probe fitting histories](data/probes).
- Validation predictions are available for [Shared 25](data/probes/shared_encoder25_validation_predictions.csv), [RANDOM 50](data/probes/random_encoder50_validation_predictions.csv), [CENTROID 50](data/probes/centroid_encoder50_validation_predictions.csv), and [COVER 50](data/probes/cover_encoder50_validation_predictions.csv). All four CSVs share one shuffled row order so readers can reproduce paired comparisons.
- [Metric definitions](data/metric_definitions.json), [source hashes](provenance/source_files.json), and [verification of the matched AUCs](provenance/package_verification.json).
- Regenerate the figures with `python render_figures.py` from this directory. The script uses NumPy and Matplotlib.
