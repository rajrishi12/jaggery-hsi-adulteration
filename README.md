# Hyperspectral Detection of Sugar Adulteration in Jaggery

Detects refined-sugar adulteration in organic **sugarcane** and **palm (palmyra)** jaggery
from a single hyperspectral image, using classical machine learning (SVM, Random Forest,
XGBoost). Non-destructive: no melting, no chemicals.

**Team:** Varnika Mamidala (AP24110010650) · Rajrishi Akana (AP24110011222) ·
Puzith Rohhan Sai Challa (AP24110011325) — B.Tech CSE (AIML), SRM University-AP

## Results (unseen test blocks)

| Model | Sugarcane (14) | Palm (6) | Combined (19) | Sugar % RMSE (combined) |
|---|---|---|---|---|
| SVM / SVR | 92.9% | 83.3% | 89.5% | 8.3 |
| Random Forest | **100%** | 83.3% | **94.7%** | 6.7 |
| XGBoost | **100%** | 83.3% | **94.7%** | **6.3** (R² 0.94) |

Key wavelengths: **856–878 nm** and **973–985 nm** (near-infrared).
A model trained on one jaggery type does not transfer to the other (17–43% accuracy).

## Dataset

- Camera: Specim IQ — 204 bands, 397–1004 nm, 512 × 512 px, calibrated reflectance (ENVI `.hdr/.dat`)
- Samples: organic sugarcane and palm jaggery with 0, 10, 30, 50, 70 and 100% refined sugar
- 13 scans, 30 blocks outlined by hand in makesense.ai (COCO JSON files in this repo)
- Split: 1 training block per sugar level per type (11 blocks); 19 test blocks never seen in training

The hyperspectral scans (~200 MB each) are **not** in this repository. Place the scan folders
(e.g. `176(palm 10%)/results/REFLECTANCE_176.hdr`) anywhere inside one data folder; the code
finds each scan by its number. Edit `SCANS` in `config.py` to match your scans.

## Project structure

| File | Step |
|---|---|
| `config.py` | Settings: scan list (`SCANS`), sugar levels, all parameters |
| `data_loading.py` | 1. Read ENVI cubes and block outlines, segmentation, train/test split |
| `preprocessing.py` | 2. Noisy-band removal (204 → 194), edge/glare removal, Savitzky–Golay smoothing, SNV |
| `feature_extraction.py` | 3. Mean spectra, PCA, wavelength importance |
| `models.py` | 4. SVM, Random Forest, XGBoost (classification + regression) |
| `evaluation.py` | 5. Accuracy, F1, confusion matrices, RMSE, R², pixel sugar maps |
| `jaggery_pipeline.py` | Runs steps 1–5 and writes all results |
| `predict_new.py` | Trains/saves a final model and predicts sugar in a new scan |
| `*_labels.json` | Block outlines and sugar labels (COCO format) |

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

(On Windows, if `pip` does not work, use `python -m pip install -r requirements.txt`.)

## Run the full pipeline

From inside this folder, with `<DATA>` = the folder that contains the scan folders:

```
python jaggery_pipeline.py --data "<DATA>" --out results --labels palm_labels.json sugarcane_labels.json test_scan_labels.json
```

Takes 5–15 minutes. Outputs in `results/`:

| File | Contents |
|---|---|
| `segmentation/<scan>.png` | Blocks found in each scan, labelled TRAIN / test — check these first |
| `log.txt` | Per-scan loading log |
| `blocks.csv`, `spectra.csv` | Dataset table and mean spectrum of every block |
| `fig1_mean_spectra.png` | Mean reflectance per sugar level |
| `fig2_pca.png` | PCA of training pixels (● sugarcane, ▲ palm, ■ pure sugar) |
| `fig5_wavelength_importance.png`, `top_wavelengths.txt` | Most important wavelengths |
| `cm_<experiment>_<model>.png` | Confusion matrices |
| `pred_<experiment>_<model>.png` | Predicted vs actual sugar % |
| `maps/` | Pixel-level sugar maps of test blocks |
| `summary.csv` | Results table (accuracy / RMSE per experiment and model) |
| `results.json` | All metrics and per-block predictions |

Experiments: `sugarcane`, `palm`, `combined`, `cane_to_palm`, `palm_to_cane`.

## Predict a new scan

1. Train and save the model once (~2 minutes):

   ```
   python predict_new.py train --data "<DATA>" --labels palm_labels.json sugarcane_labels.json test_scan_labels.json --train-blocks-only
   ```

   `--train-blocks-only` keeps the test scans unseen; leave it out to train on all blocks.

2. Predict (a file window opens — select the scan's `results/REFLECTANCE_<scan>.hdr`):

   ```
   python predict_new.py predict
   ```

   Or give the folder directly: `python predict_new.py predict --scan "<DATA>/170(all palm for test)"`.
   Optionally type the true sugar % per block (reading order) to print accuracy,
   e.g. scan 170: `0 10 30 50 70 100`, scan 151: `10 30 50 70`.

   Output in `predictions/<scan>/`: `blocks.png`, `sugar_map.png`, `predictions.csv`.

## Limitations

- One training block per sugar level and jaggery type; test blocks from the same batches
- Small dataset — deep learning (1D/3D CNN) not used to avoid overfitting
- Same camera, lighting and background for all scans
