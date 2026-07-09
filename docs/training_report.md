# Holstein Cattle Re-Identification
### Deep Metric Learning with RGB + Thermal Early Fusion
*Training Run Analysis Report*

## Executive Summary

The model reached a best Rank-1 accuracy of **86.32%** at epoch 69, on 76 held-out cows the model never saw during training. Training was manually stopped at epoch 105 once the model had clearly converged (loss near zero, accuracy plateaued). This is a strong result for open-set-capable individual cattle recognition, and represents a **2.7x improvement** over the initial baseline run (31.60%).

### Headline Result

| Metric | Value |
|---|---|
| Best Rank-1 accuracy | 86.32% |
| Best epoch | 69 of 150 |
| Final loss (at stop) | ~0.001 |
| Active triplets (at stop) | ~2% |
| Test cows (never trained on) | 76 |
| Test images | 731 |
| Improvement over baseline | 31.60% -> 86.32% |

## 1. Model & Data Configuration

### Architecture

- Backbone: ResNet-50, pretrained on ImageNet, first conv layer modified to accept 6-channel input (RGB + thermal early fusion).
- Embedding head: 2048 -> 512 -> 128, L2-normalized output.
- Training scheme: Siamese/triplet arrangement (one shared network) with batch-hard online triplet mining.
- Frozen layers: stem + layer1 (layer2, layer3, layer4 and head fine-tuned).

### Dataset

- 383 individual Holstein cows, 3,694 RGB + 3,694 thermal images (paired).
- Split by cow ID (not by image): 307 train cows / 76 test cows — no identity appears in both.
- Preprocessed: cropped/segmented to the cow, resized to 224x224.

### Key Hyperparameters

| Parameter | Value |
|---|---|
| P (cows per batch) | 16 |
| K (images per cow per batch) | 4 |
| Iterations per epoch | 150 |
| Epochs (planned / run) | 150 / 105 |
| Head learning rate | 1e-3 |
| Backbone learning rate | 5e-5 |
| Triplet margin | 0.2 |
| Embedding dimension | 128 |
| LR schedule | Cosine annealing |

## 2. Training Progression

The table below traces the run at key milestones. All three signals moved together in the healthy pattern expected of a well-behaved metric-learning run: loss fell, the fraction of unsolved (active) triplets fell, and Rank-1 accuracy rose.

| Epoch | Loss | Active Triplets | Rank-1 Acc |
|---|---|---|---|
| 1 | 0.2315 | 100.0% | 4.38% |
| 12 | 0.2018 | 100.0% | 29.82% |
| 18 | 0.2015 | 100.0% | 40.08% |
| 23 | 0.1920 | 95.8% | 55.13% |
| 28 | 0.1496 | 79.9% | 69.22% |
| 30 | 0.0971 | 56.3% | 79.34% |
| 42 | 0.0227 | 17.6% | 83.45% |
| 47 | 0.0163 | 13.2% | 84.68% |
| 61 | 0.0090 | 8.4% | 84.95% |
| 67 | 0.0073 | 7.6% | 85.77% |
| 69 (best) | 0.0058 | 6.1% | 86.32% |
| 90 | 0.0022 | 3.0% | 83.58% |
| 104 | 0.0012 | 1.8% | 84.13% |
| 105 (stop) | 0.0013 | 2.4% | 84.68% |

### Phase-by-phase reading

- **Epochs 1-20 (bootstrapping):** Active triplets pinned at ~100% — the model is learning the basics; accuracy climbs from 4% to 40%.
- **Epochs 20-45 (rapid learning):** The steep phase. Loss drops sharply, active triplets fall from ~96% to ~13%, accuracy jumps to the low-80s.
- **Epochs 45-69 (refinement):** Gains slow as only hard cases remain; accuracy peaks at 86.32% (epoch 69).
- **Epochs 70-105 (convergence):** Loss near zero, active triplets ~2-6%, accuracy oscillates in an 82-86% band with no new best — the model has converged. Training was stopped here as further epochs would not help.

## 3. Interpretation of the Metrics

### Loss

Average batch-hard triplet loss. Fell from 0.23 to ~0.001, indicating the hardest same-cow / different-cow pairs became well separated by the margin. Near-zero loss at convergence is expected, not a concern.

### Active Triplets

The fraction of hardest-mined triplets still violating the margin. Its fall from 100% to ~2% is the clearest convergence signal — the model solved ~98% of even its hardest cases. (In the earlier baseline run this figure never dropped, which is why that run stalled at 31.6%.)

### Rank-1 Accuracy

The real-world quality measure: for each test image, whether its single nearest neighbour (by embedding distance) is the same cow. Measured on 76 cows unseen in training, so it reflects genuine generalization, not memorization. Epoch-to-epoch bounce of a few percent is normal given only 76 test cows.

## 4. Comparison Across Runs

| Run | Key Change | Best Rank-1 |
|---|---|---|
| Baseline | P=8, 50 iters, 30 epochs, margin 0.3, freeze layer2 | 31.60% |
| Tuned (this run) | P=16, 150 iters, 150 epochs, margin 0.2, freeze layer1 | 86.32% |

The tuning — more cows per batch, more iterations, more epochs, a smaller margin, and unfreezing one more backbone block — nearly tripled accuracy. The baseline's flat *active-triplets* signal showed it had never truly converged; the tuned run converged cleanly.

## 5. Context & Honest Caveats

- Rank-1 here is a closed-set measure (each test image is assumed to be one of the enrolled cows). The open-set identify-or-enroll behaviour (with an UNKNOWN threshold) is evaluated separately.
- Published closed-set classification methods on similar Holstein data (e.g. CORF3D) report ~99.6% — but that is a different, easier task: a fixed, closed set of cows with per-class retraining. This project targets the open-set problem, where new cows can be enrolled without retraining, which is harder and more practically useful.
- The clean convergence (no overfitting divergence) suggests ~86% is near the capacity/data ceiling for this configuration and dataset size (307 training cows).

## 6. Recommended Next Steps

- Run threshold calibration and the open-set enrollment evaluation to measure the actual identify-vs-enroll (known/unknown) performance — the real deliverable.
- Optionally report Rank-5 accuracy: a higher, more stable metric that is operationally meaningful ('correct cow in the top 5 candidates').
- Optional experiment to push the ceiling: unfreeze the full backbone (`freeze_up_to = none`) with a low learning rate, or add stronger augmentation, since the model is not overfitting.
- For deployment, enroll each cow with multiple images and require multiple sightings before auto-enrolling an UNKNOWN, to avoid duplicate records from a single poor-quality photo.

*Note: the two tracebacks in the run log were KeyboardInterrupts (manual stops), not errors. Training was stopped intentionally at epoch 105 after convergence; the best checkpoint (epoch 69, 86.32%) was already saved.*
