"""
Jaggery sugar-adulteration detection with hyperspectral imaging.

Runs the whole pipeline, one module per step:
  config.py              settings (scan list, sugar levels, parameters)
  1. data_loading.py       HSI dataset: read cubes, find blocks, split
  2. preprocessing.py      noisy-band removal, edge/glare removal,
                           Savitzky-Golay smoothing, SNV normalization
  3. feature_extraction.py mean spectra, PCA, wavelength importance
  4. models.py             SVM, Random Forest, XGBoost
  5. evaluation.py         accuracy / F1 / confusion matrix, RMSE,
                           sugar maps, per-block error analysis

Usage:
    python jaggery_pipeline.py --data ".." --out ..\\results --labels palm_labels.json sugarcane_labels.json test_scan_labels.json
"""
import argparse
import json
import os
import sys

# everything is re-exported here so "import jaggery_pipeline as jp"
# (predict_new.py, the demo notebook) keeps working
from config import *              # noqa: F401,F403
from data_loading import *        # noqa: F401,F403
from preprocessing import *       # noqa: F401,F403
from feature_extraction import *  # noqa: F401,F403
from models import *              # noqa: F401,F403
from evaluation import *          # noqa: F401,F403

from data_loading import collect, load_annotations, save_tables, stack
from evaluation import run_experiment, save_summary
from feature_extraction import plot_pca, plot_spectra
from preprocessing import preprocess

EXPERIMENTS = [
    # name,          train on,                test on
    ("sugarcane",    ["sugarcane"],           ["sugarcane"]),
    ("palm",         ["palm"],                ["palm"]),
    ("combined",     ["sugarcane", "palm"],   ["sugarcane", "palm"]),
    ("cane_to_palm", ["sugarcane"],           ["palm"]),
    ("palm_to_cane", ["palm"],                ["sugarcane"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="folder that contains the scan folders")
    ap.add_argument("--out", default="results")
    ap.add_argument("--labels", nargs="*", default=[],
                    help="COCO annotation JSON file(s) with block outlines")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1 + 2. HSI dataset, noisy-band removal, block cleaning
    print("== 1. Loading scans and finding blocks ==")
    blocks, wl = collect(args.data, args.out, load_annotations(args.labels))
    if not blocks:
        sys.exit("No blocks found - check --data and SCANS in config.py.")
    save_tables(blocks, wl, args.out)

    # 3. spectral analysis + PCA (on preprocessed training pixels)
    print("\n== 2-3. Preprocessing and spectral analysis ==")
    plot_spectra(blocks, wl, args.out)
    tr_all = [b for b in blocks if b["split"] == "train"]
    X, y, t = stack(tr_all, "train_pix")
    plot_pca(preprocess(X), y, t, args.out)

    # 4 + 5. models + evaluation for every experiment
    print("\n== 4-5. Training models and evaluating ==")
    results = []
    for name, train_on, test_on in EXPERIMENTS:
        print(f"  experiment: {name}")
        results.append(run_experiment(name, blocks, train_on, test_on,
                                      args.out, wl))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    save_summary(results, args.out)
    print(f"\nDone. Results in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
