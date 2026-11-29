"""
Step 3 - Spectral analysis and feature extraction
  1. Mean reflectance spectrum of every sugar level   (fig1_mean_spectra.png)
  2. PCA of the preprocessed training pixels          (fig2_pca.png)
  3. PCA feature reducer (194 bands -> 30 components) used before SVM / SVR
  4. Feature selection: Random Forest wavelength importance
     (fig5_wavelength_importance.png, top_wavelengths.txt)
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import COLORS, PCA_BANDS, SUGAR_LEVELS


def plot_spectra(blocks, wl, out):
    """Mean reflectance spectrum per sugar level, one panel per type."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, jt in zip(axes, ["sugarcane", "palm"]):
        for s in SUGAR_LEVELS:
            ms = [b["mean"] for b in blocks
                  if b["sugar"] == s and (b["jtype"] == jt or s == 100)]
            if ms:
                ax.plot(wl, np.mean(ms, axis=0), color=COLORS[s],
                        label=f"{s}%", lw=1.8)
        ax.set_title(f"{jt.capitalize()} jaggery")
        ax.set_xlabel("Wavelength (nm)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Reflectance")
    axes[1].legend(title="Sugar", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_mean_spectra.png"), dpi=150)
    plt.close(fig)


def plot_pca(X, y, jt, out):
    """2-D PCA scatter of preprocessed pixels, coloured by sugar level."""
    p = PCA(n_components=2).fit(X)
    Z = p.transform(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    for s in SUGAR_LEVELS:
        for t, mk in [("sugarcane", "o"), ("palm", "^"), ("sugar", "s")]:
            sel = (y == s) & (jt == t)
            if sel.any():
                ax.scatter(Z[sel, 0], Z[sel, 1], s=6, alpha=0.4,
                           color=COLORS[s], marker=mk)
    for s in SUGAR_LEVELS:
        ax.scatter([], [], color=COLORS[s], label=f"{s}%")
    ax.scatter([], [], marker="o", color="gray", label="sugarcane")
    ax.scatter([], [], marker="^", color="gray", label="palm")
    ax.scatter([], [], marker="s", color="gray", label="pure sugar")
    ax.legend(fontsize=7, ncol=2)
    v = p.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({v[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({v[1]:.1f}%)")
    ax.set_title("PCA of training pixels")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_pca.png"), dpi=150)
    plt.close(fig)


def pca_features(n_components=PCA_BANDS):
    """Standardize the bands, then compress 194 bands -> n_components
    principal components (used in front of SVM / SVR)."""
    return make_pipeline(StandardScaler(), PCA(n_components))


def wavelength_importance(rf, wl, out, n_top=10):
    """Feature selection: which wavelengths the Random Forest relies on."""
    imp = rf.feature_importances_
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(wl, imp, color="#b2182b")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Importance")
    ax.set_title("Random Forest wavelength importance")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_wavelength_importance.png"), dpi=150)
    plt.close(fig)
    top = np.argsort(imp)[::-1][:n_top]
    with open(os.path.join(out, "top_wavelengths.txt"), "w") as f:
        f.write("\n".join(f"{wl[i]:.1f} nm" for i in sorted(top)))
    return wl[sorted(top)]
