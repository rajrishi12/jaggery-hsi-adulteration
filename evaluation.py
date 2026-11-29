"""
Step 5 - Evaluation, detection maps and error analysis
  - train each model, check it on the validation pixels
  - predict every test block (majority vote of its pixels / mean sugar %)
  - accuracy, precision, recall, F1, confusion matrix   (cm_*.png)
  - predicted vs actual sugar %, RMSE, R2              (pred_*.png)
  - pixel-level sugar maps of the test blocks           (maps/)
  - per-block predictions for error analysis            (results.json)
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)

from config import RANDOM_STATE, SUGAR_LEVELS, TEST_PIXELS_PER_BLOCK
from data_loading import stack
from feature_extraction import wavelength_importance
from models import classifiers, regressors
from preprocessing import preprocess


def subset(blocks, train_types, test_types):
    """Training / test blocks for one experiment (pure sugar always in)."""
    def ok(b, types):
        return b["jtype"] in types or b["jtype"] == "sugar"
    tr = [b for b in blocks if b["split"] == "train" and ok(b, train_types)]
    te = [b for b in blocks if b["split"] == "test" and ok(b, test_types)]
    return tr, te


def block_predict(model, b, regression):
    """Predict one test block: majority vote (class) or mean (sugar %)."""
    pix = b["test_pix"]
    if len(pix) > TEST_PIXELS_PER_BLOCK:
        i = np.random.default_rng(RANDOM_STATE).choice(
            len(pix), TEST_PIXELS_PER_BLOCK, replace=False)
        pix = pix[i]
    p = model.predict(preprocess(pix))
    if regression:
        return float(np.mean(p)), p
    vals, cnt = np.unique(p, return_counts=True)
    return vals[np.argmax(cnt)], p


def run_experiment(name, blocks, train_types, test_types, out, wl):
    tr, te = subset(blocks, train_types, test_types)
    res = {"experiment": name, "n_train_blocks": len(tr),
           "n_test_blocks": len(te), "models": {}}
    if not tr:
        return res
    Xtr, ytr, _ = stack(tr, "train_pix")
    Xva, yva, _ = stack(tr, "val_pix")
    Xtr, Xva = preprocess(Xtr), preprocess(Xva)

    # ---- classification ----
    for mname, m in classifiers().items():
        m.fit(Xtr, ytr)
        val_acc = accuracy_score(yva, m.predict(Xva))
        r = {"val_pixel_accuracy": round(val_acc, 4)}
        if te:
            yt = np.array([b["sugar"] for b in te])
            yp = np.array([block_predict(m, b, False)[0] for b in te])
            r.update(
                test_block_accuracy=round(accuracy_score(yt, yp), 4),
                precision=round(precision_score(yt, yp, average="macro",
                                                zero_division=0), 4),
                recall=round(recall_score(yt, yp, average="macro",
                                          zero_division=0), 4),
                f1=round(f1_score(yt, yp, average="macro",
                                  zero_division=0), 4),
                predictions=[(b["scan"], b["block"], int(b["sugar"]),
                              int(p)) for b, p in zip(te, yp)])
            labels = [s for s in SUGAR_LEVELS
                      if s in set(yt) | set(yp)]
            cm = confusion_matrix(yt, yp, labels=labels)
            plot_cm(cm, labels, f"{name} - {mname}",
                    os.path.join(out, f"cm_{name}_{mname}.png"))
        res["models"][f"clf_{mname}"] = r
        if mname == "RandomForest" and name == "combined":
            wavelength_importance(m, wl, out)

    # ---- regression ----
    for mname, m in regressors().items():
        m.fit(Xtr, ytr.astype(float))
        pv = m.predict(Xva)
        r = {"val_pixel_R2": round(r2_score(yva, pv), 4),
             "val_pixel_RMSE": round(float(np.sqrt(
                 mean_squared_error(yva, pv))), 3)}
        if te:
            yt = np.array([b["sugar"] for b in te], float)
            yp = np.array([block_predict(m, b, True)[0] for b in te])
            r.update(test_block_R2=round(r2_score(yt, yp), 4)
                     if len(set(yt)) > 1 else None,
                     test_block_RMSE=round(float(np.sqrt(
                         mean_squared_error(yt, yp))), 3),
                     predictions=[(b["scan"], b["block"], float(b["sugar"]),
                                   round(float(p), 2))
                                  for b, p in zip(te, yp)])
            plot_pred(yt, yp, f"{name} - {mname}",
                      os.path.join(out, f"pred_{name}_{mname}.png"))
            if name == "combined" and mname == "RandomForest":
                plot_maps(m, te, out)
        res["models"][f"reg_{mname}"] = r
    return res


def plot_cm(cm, labels, title, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), [f"{l}%" for l in labels])
    ax.set_yticks(range(len(labels)), [f"{l}%" for l in labels])
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_pred(yt, yp, title, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(yt, yp, s=40, color="#2166ac")
    ax.plot([0, 100], [0, 100], "k--", lw=1)
    ax.set_xlabel("Actual sugar (%)")
    ax.set_ylabel("Predicted sugar (%)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_maps(model, te, out):
    """Detection map: predicted sugar % of every pixel in each test block."""
    os.makedirs(os.path.join(out, "maps"), exist_ok=True)
    for b in te[:12]:
        cube, m = b["crop"]
        pix = cube[m]
        ok = np.all(np.isfinite(pix), axis=1)
        pred = np.full(m.shape, np.nan)
        vals = np.full(len(pix), np.nan)
        vals[ok] = model.predict(preprocess(pix[ok]))
        pred[m] = vals
        fig, ax = plt.subplots(figsize=(3.5, 3))
        im = ax.imshow(pred, cmap="RdYlGn_r", vmin=0, vmax=100)
        ax.set_title(f"{b['jtype']} {b['sugar']}% (scan {b['scan']})",
                     fontsize=8)
        ax.axis("off")
        fig.colorbar(im, ax=ax, label="Predicted sugar %")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "maps",
                                 f"map_{b['scan']}_{b['block']}.png"),
                    dpi=130)
        plt.close(fig)


def save_summary(results, out):
    """summary.csv: one row per experiment x model x task."""
    lines = ["experiment,model,task,val_pixel,test_block_metric,"
             "n_train_blocks,n_test_blocks"]
    for r in results:
        for mk, v in r["models"].items():
            task = "classification" if mk.startswith("clf") else "regression"
            val = v.get("val_pixel_accuracy", v.get("val_pixel_R2"))
            tst = v.get("test_block_accuracy",
                        v.get("test_block_RMSE", ""))
            lines.append(f"{r['experiment']},{mk[4:]},{task},{val},{tst},"
                         f"{r['n_train_blocks']},{r['n_test_blocks']}")
    with open(os.path.join(out, "summary.csv"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
