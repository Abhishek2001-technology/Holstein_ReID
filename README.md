# Holstein_ReID

Individual Holstein cattle re-identification (Re-ID) using deep metric learning on paired RGB + thermal imagery. Given a photo of a cow, the system either recognizes it as a known individual or flags it as new for enrollment — **no retraining required** to add new cows.

## How it works

- Each RGB + thermal image pair is fused into a single 6-channel input and passed through a fine-tuned **ResNet-50** backbone, producing a 128-dimensional L2-normalized embedding ("fingerprint") per photo.
- The model is trained with **batch-hard triplet loss**: same-cow photos are pulled together in embedding space, different-cow photos are pushed apart.
- Identification is just nearest-neighbor search in embedding space against a calibrated distance **threshold**. New cows are enrolled by storing an embedding — no retraining needed.

See [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md) for the complete project documentation (dataset origin, preprocessing, architecture, training, GPU requirements, and references), [`docs/how_it_works.md`](docs/how_it_works.md) for a plain-language walkthrough, and [`docs/project_report.md`](docs/project_report.md) / [`docs/training_report.md`](docs/training_report.md) for results and analysis.

> **GPU required.** Training is computationally demanding (~60s/epoch on GPU; CPU training is impractical). This project was trained end-to-end on a **paid Colab GPU tier** — see [`notebooks/Holstein_cattle_detection.ipynb`](notebooks/Holstein_cattle_detection.ipynb) for the full execution log, and [Section 8 of the documentation](docs/DOCUMENTATION.md#8-training-execution--gpu-requirements) for details.

## Results

| Metric | Value |
|---|---|
| Rank-1 accuracy (closed-set, unseen cows) | **86.32%** |
| Same/different separation accuracy | **99.11%** |
| Open-set identification (full test) | **87.50%** |

Trained on 383 individual Holstein cows (3,694 paired RGB+thermal images), split 307 train / 76 test **by cow identity** (test cows never appear in training).



## Project structure

```
Holstein_ReID/
├── src/                    # Core library code (imported by scripts)
│   ├── dataset.py          # RGB+thermal paired dataset loader
│   ├── model.py             # EmbeddingNet (ResNet-50, 6-channel input)
│   ├── losses.py            # Batch-hard triplet loss
│   └── sampler.py           # Train/test split + PK batch sampler
├── scripts/                 # Executable entry points
│   ├── train.py              # Train the model
│   ├── enroll_and_identify.py  # Calibrate / enroll / identify CLI
│   ├── bulk_enroll.py         # Build a persistent herd database
│   ├── identify_live.py       # Identify a photo against the herd
│   ├── evaluate_enrollment.py # Open-set evaluation (known vs unknown)
│   ├── demo_multi_enroll.py   # Demo: multi-photo enrollment robustness
│   ├── show_splits.py         # Show the fixed train/test cow split
│   ├── show_status.py         # Show live enrollment status
│   ├── test_random_image.py   # Quick sanity-check identification
│   └── view_images.py         # Visualize RGB/thermal/6-channel input
├── docs/                     # Reports and guides
│   ├── project_report.md
│   ├── training_report.md
│   └── how_it_works.md
├── assets/                   # Example images used in docs
├── notebooks/
│   └── Holstein_cattle_detection.ipynb   # Original Colab execution
├── checkpoints/               # Trained weights go here (gitignored)
├── data/                       # Preprocessed.zip goes here (gitignored)
├── requirements.txt
└── .gitignore
```

## Setup

```bash
git clone https://github.com/Abhishek2001-technology/Holstein_ReID.git
cd Holstein_ReID
pip install -r requirements.txt
```

**Data:** place your `Preprocessed.zip` (RGB+Thermal image pairs, structured as `Preprocessed/RGB/<cow_id>/*.jpg` and `Preprocessed/Thermal/<cow_id>/*.jpg`) into `data/`. This repo does not include the dataset or trained weights — they're excluded via `.gitignore` due to size. Host them separately (e.g. a release asset, cloud storage, or Git LFS) and link them here.

The source images come from the [Holstein Cattle Recognition dataset on DataverseNL](https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/7M108F) (383 cows, 3,694 RGB+thermal pairs, Dairy Campus Leeuwarden). `Preprocessed.zip` is produced by thermal-guided **segmentation** of the cow from the background and **inpainting** of occluding milking-station rails (fast marching algorithm), following the pipeline described in the CORF3D paper — see [`docs/DOCUMENTATION.md` Section 5](docs/DOCUMENTATION.md#5-data-preprocessing--segmentation--inpainting) for full details.

## Usage

All scripts are run from the repo root:

```bash
# 1. Train the model
python scripts/train.py

# 2. Calibrate the known/unknown distance threshold
python scripts/enroll_and_identify.py --calibrate

# 3. Evaluate open-set identify-or-enroll performance
python scripts/evaluate_enrollment.py

# 4. Build a persistent herd database
python scripts/bulk_enroll.py

# 5. Identify a photo against the herd
python scripts/identify_live.py <cow_folder> <image_filename>

# 6. Check live enrollment status
python scripts/show_status.py
```

See [`docs/project_report.md`](docs/project_report.md) for the full workflow and rationale, and `notebooks/Holstein_cattle_detection.ipynb` for the original end-to-end Colab run (training log, calibration, evaluation, and live identification demos).

## Key design decisions

- **Split by cow, not by photo** — test cows are never seen during training, so evaluation reflects genuine generalization.
- **One shared model, run multiple times** — there's no separate "Siamese network"; the same weights embed every photo so distances are comparable.
- **Multi-photo enrollment** — enrolling a cow with 3–5 photos meaningfully rescues identifications that a single reference photo would miss (see `demo_multi_enroll.py`).

## Acknowledgements

This project is inspired by the CORF3D recognition pipeline (thermal-guided segmentation, inpainting of occluding milking-station equipment, and RGB+thermal fusion) proposed in:

> Bhole, A., Udmale, S. S., Falzon, O., & Azzopardi, G. (2022). CORF3D contour maps with application to Holstein cattle recognition from RGB and thermal images. *Expert Systems with Applications*, 192, 116354. https://research.rug.nl/en/publications/corf3d-contour-maps-with-application-to-holstein-cattle-recogniti/

The underlying dataset (383 cows, 3,694 RGB+thermal image pairs, Dairy Campus, Leeuwarden NL) is from the same research group: https://dataverse.nl/dataset.xhtml?persistentId=doi:10.34894/7M108F

**With thanks to Prof. Dr. Sandeep S. Udmale, Veermata Jijabai Technological Institute (VJTI), Mumbai**, co-author of the CORF3D paper, for guidance on the recognition process that inspired this project.

 