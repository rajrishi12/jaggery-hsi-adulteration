"""
Test the jaggery sugar model on NEW scans.

Step 1 - train and save the final model (once):
    python predict_new.py train --data ".." --labels palm_labels.json sugarcane_labels.json test_scan_labels.json

    By default it trains on ALL labelled blocks (more data = better model).
    Add --train-blocks-only to use only the training blocks (for an honest
    test on scans 151 / 170).

Step 2 - predict a scan:
    python predict_new.py predict
        -> a window opens; select the scan's .hdr file
           (e.g. 170(...)/results/REFLECTANCE_170.hdr), then type the true
           sugar % per block or press Enter to skip. The result figures open
           automatically.
    or give the folder directly:
    python predict_new.py predict --scan "../new scans/190"

    Optional:
      --labels new_labels.json   use your makesense outlines for the new scan
                                 (default: every *labels*.json next to this
                                 script is checked for the scan number)
      --sugar-block              also look for a white pure-sugar block
      --true 0 10 30             true sugar % per block (reading order), to
                                 print accuracy

Output (in predictions/<scan>/):
  blocks.png      the scan with each block's predicted class and sugar %
  sugar_map.png   pixel-level sugar map of each block
  predictions.csv one row per block
"""
import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jaggery_pipeline as jp  # noqa: E402

MODEL_FILE = "jaggery_model.pkl"


def train(args):
    ann = jp.load_annotations(args.labels)
    blocks, wl = jp.collect(args.data, "train_log", ann)
    rng = np.random.default_rng(jp.RANDOM_STATE)
    X, y = [], []
    for b in blocks:
        if b["split"] == "train":
            pix = np.vstack([b["train_pix"], b["val_pix"]])
        elif args.train_blocks_only:
            continue
        else:
            pix = b["test_pix"]
            pix = pix[rng.choice(len(pix), min(jp.PIXELS_PER_BLOCK, len(pix)),
                                 replace=False)]
        X.append(pix)
        y += [b["sugar"]] * len(pix)
    X = jp.preprocess(np.vstack(X))
    y = np.array(y)
    clf = jp.classifiers()["RandomForest"].fit(X, y)
    reg = jp.regressors()["RandomForest"].fit(X, y.astype(float))
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"clf": clf, "reg": reg, "wl": wl,
                     "trim": jp.TRIM_BANDS,
                     "train_blocks_only": args.train_blocks_only}, f)
    used = "training blocks only" if args.train_blocks_only else "all blocks"
    print(f"Saved {MODEL_FILE}: Random Forest trained on {len(y)} pixels "
          f"({used}).")


def choose_scan():
    """Open a file window to pick the scan's .hdr file (or cancel)."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select the scan's .hdr file (e.g. results/REFLECTANCE_170.hdr)",
        filetypes=[("ENVI header", "*.hdr"), ("All files", "*.*")])
    root.destroy()
    if not path:
        sys.exit("No file selected.")
    folder = os.path.dirname(path)
    # Specim IQ: REFLECTANCE is in <scan>/results, raw cube in <scan>/capture
    if os.path.basename(folder).lower() in ("results", "capture"):
        folder = os.path.dirname(folder)
    print(f"Selected scan folder: {folder}")
    return folder


def ask_true_values():
    s = input("True sugar % per block in reading order, e.g. 0 10 30 "
              "(press Enter to skip): ").strip()
    if not s:
        return None
    try:
        return [int(v) for v in s.replace(",", " ").split()]
    except ValueError:
        print("Could not read those numbers - skipping accuracy.")
        return None


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(os.path.abspath(path))
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
    except Exception:
        pass


def predict(args):
    if not os.path.exists(MODEL_FILE):
        sys.exit(f"{MODEL_FILE} not found - run 'python predict_new.py train' "
                 "first.")
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    picked = not args.scan
    if picked:
        args.scan = choose_scan()
        if args.true is None:
            args.true = ask_true_values()
    if not args.labels:
        # use any makesense label files next to this script automatically
        here = os.path.dirname(os.path.abspath(__file__))
        args.labels = sorted(glob.glob(os.path.join(here, "*labels*.json")))
    cube, wl, how = jp.load_scan(args.scan)
    cube, wl = jp.remove_noisy_bands(cube, wl, model["trim"])
    if len(wl) != len(model["wl"]):
        sys.exit("Band count differs from the training data - "
                 "use scans from the same camera.")

    key = re.match(r"\d+", os.path.basename(os.path.normpath(args.scan)))
    key = key.group() if key else "scan"
    ann = jp.load_annotations(args.labels) if args.labels else {}
    if key in ann:
        masks, img, _ = jp.masks_from_annotations(ann[key], cube, wl)
        seg = "annotations"
    else:
        masks, img = jp.segment_blocks(cube, wl, find_sugar=args.sugar_block)
        seg = "automatic"
    if not masks:
        sys.exit("No blocks found. Try --labels with your own outlines.")

    out = os.path.join("predictions", key)
    os.makedirs(out, exist_ok=True)
    rows, maps = [], []
    for i, m in enumerate(masks):
        pix = cube[m]
        ok = np.all(np.isfinite(pix), axis=1)
        X = jp.preprocess(pix[ok])
        cls = model["clf"].predict(X)
        vals, cnt = np.unique(cls, return_counts=True)
        level = int(vals[np.argmax(cnt)])
        conf = cnt.max() / cnt.sum() * 100
        pct = model["reg"].predict(X)
        rows.append((i, level, conf, float(pct.mean())))
        mp = np.full(m.shape, np.nan)
        tmp = np.full(len(pix), np.nan)
        tmp[ok] = pct
        mp[m] = tmp
        r, c = np.nonzero(m)
        maps.append(mp[r.min():r.max() + 1, c.min():c.max() + 1])

    # table
    print(f"\nScan {key}: {len(masks)} block(s) found ({seg} segmentation)")
    print(f"{'block':>5} {'class':>7} {'votes':>7} {'sugar %':>8}"
          + (f" {'true':>5}" if args.true else ""))
    for j, (i, level, conf, pct) in enumerate(rows):
        t = f" {args.true[j]:>5}" if args.true and j < len(args.true) else ""
        print(f"{i:>5} {level:>6}% {conf:>6.0f}% {pct:>8.1f}{t}")
    if args.true:
        n = min(len(args.true), len(rows))
        acc = np.mean([rows[j][1] == args.true[j] for j in range(n)]) * 100
        rmse = np.sqrt(np.mean([(rows[j][3] - args.true[j]) ** 2
                                for j in range(n)]))
        print(f"\nAccuracy: {acc:.0f}%   RMSE: {rmse:.1f} % sugar")
    with open(os.path.join(out, "predictions.csv"), "w") as f:
        f.write("block,predicted_class,vote_percent,predicted_sugar_pct\n")
        for i, level, conf, pct in rows:
            f.write(f"{i},{level},{conf:.1f},{pct:.2f}\n")

    # overlay figure (PNG orientation)
    H = img.shape[0]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.rot90(img, -1), cmap="gray")
    lab = np.zeros(img.shape, int)
    for i, m in enumerate(masks):
        lab[m] = i + 1
    ax.imshow(np.ma.masked_equal(np.rot90(lab, -1), 0), cmap="tab10",
              vmin=0, vmax=10, alpha=0.5)
    for m, (i, level, conf, pct) in zip(masks, rows):
        r, c = np.nonzero(m)
        ax.text(H - 1 - r.mean(), c.mean(), f"#{i}\n{level}%\n({pct:.0f}%)",
                ha="center", va="center", color="white", fontsize=9,
                fontweight="bold")
    ax.set_title(f"Scan {key}: predicted class (and sugar %)")
    ax.axis("off")
    fig.savefig(os.path.join(out, "blocks.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, len(maps), figsize=(2.4 * len(maps), 2.8),
                            squeeze=False)
    for ax, mp, (i, level, conf, pct) in zip(axs[0], maps, rows):
        im = ax.imshow(np.rot90(mp, -1), cmap="RdYlGn_r", vmin=0, vmax=100)
        ax.set_title(f"#{i}: {pct:.0f}%", fontsize=9)
        ax.axis("off")
    fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, label="Predicted sugar %")
    fig.savefig(os.path.join(out, "sugar_map.png"), dpi=130,
                bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figures and table in {out}/")
    if picked:
        open_file(os.path.join(out, "blocks.png"))
        open_file(os.path.join(out, "sugar_map.png"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", default="..")
    t.add_argument("--labels", nargs="*", default=[])
    t.add_argument("--train-blocks-only", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("--scan", help="Specim IQ scan folder "
                   "(leave out to pick the file in a window)")
    p.add_argument("--labels", nargs="*", default=[])
    p.add_argument("--sugar-block", action="store_true")
    p.add_argument("--true", nargs="*", type=int)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)


if __name__ == "__main__":
    main()
