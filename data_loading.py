"""
Step 1 - HSI dataset
  1. Read the Specim IQ ENVI cubes (REFLECTANCE .hdr/.dat, or raw + white/dark)
  2. Read your makesense.ai block outlines (COCO JSON)
  3. Find each jaggery block (outlines, or automatic 850/550 nm ratio)
  4. Train / validation / test split (1 training block per group)
"""
import glob
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import label as nd_label
from skimage.filters import threshold_otsu

from config import (ANN_ROTATE_CCW, MIN_BLOCK_PIXELS,
                    PIXELS_PER_BLOCK, RANDOM_STATE, SCANS, VAL_FRACTION)
from preprocessing import clean_block_mask, remove_noisy_bands

# ---------------------------------------------------------------------------
# ENVI reading
# ---------------------------------------------------------------------------

DTYPES = {1: np.uint8, 2: np.int16, 3: np.int32, 4: np.float32,
          5: np.float64, 12: np.uint16, 13: np.uint32, 14: np.int64,
          15: np.uint64}


def read_hdr(path):
    text = open(path, "r", errors="ignore").read()
    meta = {}
    for m in re.finditer(r"(\w[\w ]*?)\s*=\s*(\{[^}]*\}|[^\n]*)", text):
        key = m.group(1).strip().lower()
        val = m.group(2).strip()
        if val.startswith("{"):
            val = [v.strip() for v in val[1:-1].split(",") if v.strip()]
        meta[key] = val
    return meta


def find_data_file(hdr_path):
    base = os.path.splitext(hdr_path)[0]
    for ext in ("", ".raw", ".dat", ".img", ".bil", ".bip", ".bsq"):
        if os.path.isfile(base + ext) and not (base + ext).endswith(".hdr"):
            return base + ext
    raise FileNotFoundError(f"No data file next to {hdr_path}")


def read_envi(hdr_path):
    """Return cube (rows, cols, bands) as float32 and wavelengths."""
    meta = read_hdr(hdr_path)
    rows, cols = int(meta["lines"]), int(meta["samples"])
    bands = int(meta["bands"])
    dtype = np.dtype(DTYPES[int(meta["data type"])])
    if str(meta.get("byte order", "0")) == "1":
        dtype = dtype.newbyteorder(">")
    offset = int(meta.get("header offset", 0))
    inter = str(meta.get("interleave", "bil")).lower()
    raw = np.fromfile(find_data_file(hdr_path), dtype=dtype,
                      offset=offset, count=rows * cols * bands)
    if inter == "bil":
        cube = raw.reshape(rows, bands, cols).transpose(0, 2, 1)
    elif inter == "bip":
        cube = raw.reshape(rows, cols, bands)
    else:  # bsq
        cube = raw.reshape(bands, rows, cols).transpose(1, 2, 0)
    wl = meta.get("wavelength")
    wl = np.array([float(w) for w in wl]) if isinstance(wl, list) else \
        np.arange(bands, dtype=float)
    return cube.astype(np.float32), wl


def load_scan(folder):
    """Load reflectance for one scan folder.

    1. results/REFLECTANCE_*.hdr  (Specim IQ, already calibrated)
    2. raw cube + WHITEREF + DARKREF -> calibrate
    3. any single .hdr (assumed reflectance)
    """
    refl = glob.glob(os.path.join(folder, "**", "REFLECTANCE*.hdr"),
                     recursive=True)
    if refl:
        cube, wl = read_envi(refl[0])
        return cube, wl, "reflectance file"

    hdrs = glob.glob(os.path.join(folder, "**", "*.hdr"), recursive=True)
    white = [h for h in hdrs if "white" in os.path.basename(h).lower()]
    dark = [h for h in hdrs if "dark" in os.path.basename(h).lower()]
    data = [h for h in hdrs if h not in white + dark]
    if not data:
        raise FileNotFoundError(f"No image .hdr found in {folder}")
    cube, wl = read_envi(data[0])
    if white and dark:
        w, _ = read_envi(white[0])
        d, _ = read_envi(dark[0])
        w = w.mean(axis=0, keepdims=True)
        d = d.mean(axis=0, keepdims=True)
        cube = (cube - d) / np.maximum(w - d, 1e-6)
        return cube, wl, "calibrated with white/dark"
    return cube, wl, "uncalibrated (no references found)"


def find_folder(root, key):
    """Search all sub-folders for one whose name starts with the scan
    number, e.g. '176(palm 10%)'."""
    for dirpath, dirnames, _ in os.walk(root):
        for d in sorted(dirnames):
            if re.match(rf"^{key}(\D|$)", d.strip()):
                return os.path.join(dirpath, d)
    return None


# ---------------------------------------------------------------------------
# Block outlines (makesense.ai) and segmentation
# ---------------------------------------------------------------------------

def level_from_name(name):
    """'Palm(10% sugar)' -> 10, 'Palm(Pure)' -> 0, 'Sugar 100%' -> 100."""
    n = name.lower()
    if "pure" in n:
        return 0
    m = re.search(r"(\d+)\s*%", n)
    return int(m.group(1)) if m else None


def load_annotations(paths):
    """COCO JSON (e.g. from makesense.ai) -> {scan number: [polygons]},
    with image size so polygons can be rescaled to the cube."""
    ann = {}
    for p in paths or []:
        coco = json.load(open(p))
        imgs = {im["id"]: im for im in coco["images"]}
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        this_file = {}
        for a in coco["annotations"]:
            im = imgs[a["image_id"]]
            key = re.match(r"\d+", os.path.basename(im["file_name"])).group()
            for poly in a["segmentation"]:
                xy = np.array(poly, float).reshape(-1, 2)
                this_file.setdefault(key, []).append(
                    (xy, im["width"], im["height"],
                     level_from_name(cats.get(a.get("category_id"), ""))))
        ann.update(this_file)   # a later file replaces the same scan
    return ann


def masks_from_annotations(polys, cube, wl):
    from skimage.draw import polygon as draw_polygon
    H, W = cube.shape[:2]
    sel = (wl >= 650) & (wl <= 900)
    img = np.nan_to_num(np.nanmean(cube[:, :, sel if sel.sum() >= 3
                                         else slice(None)], axis=2))
    masks = []
    labels = []
    for xy, iw, ih, lev in polys:
        x = xy[:, 0] * W / iw
        y = xy[:, 1] * H / ih
        if ANN_ROTATE_CCW:
            rows, cols = (W - 1) - x, y
        else:
            rows, cols = y, x
        m = np.zeros((H, W), bool)
        rr, cc = draw_polygon(rows, cols, shape=(H, W))
        m[rr, cc] = True
        m = clean_block_mask(m, img)
        if m is None:
            continue
        masks.append(m)
        labels.append(lev)

    order = png_order_idx(masks, W)
    return [masks[i] for i in order], img, [labels[i] for i in order]


def png_order(masks, W=512):
    return [masks[i] for i in png_order_idx(masks, W)]


def png_order_idx(masks, W=512):
    """Indices of blocks in reading order as seen in the camera PNG preview.
    The Specim IQ cube is rotated 90 deg anticlockwise relative to the
    PNG: PNG (x, y) = (W-1-row, col)."""
    pos = []
    for m in masks:
        r, c = np.nonzero(m)
        pos.append((c.mean(), W - 1 - r.mean()))        # (y, x) in PNG
    idx = sorted(range(len(masks)), key=lambda i: pos[i][0])
    rows, cur = [], []
    for i in idx:                       # new row when y jumps > 60 px
        if cur and pos[i][0] - pos[cur[0]][0] > 60:
            rows.append(cur)
            cur = []
        cur.append(i)
    if cur:
        rows.append(cur)
    return [i for row in rows for i in sorted(row, key=lambda i: pos[i][1])]


def segment_blocks(cube, wl, find_sugar=False):
    """Automatic segmentation (used when a scan has no outlines).
    Jaggery blocks: high 850/550 nm ratio (excludes paper, tile and
    shadows). Optional white sugar block: darker than paper in NIR,
    ratio slightly above paper."""
    from scipy.ndimage import uniform_filter, binary_opening, binary_fill_holes

    def band(w):
        return uniform_filter(np.nan_to_num(
            cube[:, :, np.argmin(abs(wl - w))]), 3)

    nir, vis = band(850), band(550)
    ratio = nir / np.maximum(vis, 1e-3)
    img = nir
    masks = []
    # ignore very dark pixels (black surroundings) where the ratio is noise
    valid = nir > 0.1 * np.percentile(nir, 99)
    ratio = np.where(valid, ratio, np.median(ratio[valid]))

    if np.percentile(ratio, 99) > 1.6 * np.median(ratio):   # jaggery present
        rv = ratio[valid]
        thr = threshold_otsu(np.clip(rv, 0, np.percentile(rv, 99.5)))
        jag = (ratio > thr) & valid
        jag = binary_fill_holes(binary_opening(jag, iterations=2))
        lab, n = nd_label(jag)
        comps = [lab == i for i in range(1, n + 1)]
        comps = [m for m in comps if m.sum() >= 2000]
        if comps:
            big = max(m.sum() for m in comps)
            masks += [m for m in comps if m.sum() >= 0.5 * big]
    else:
        jag = np.zeros(nir.shape, bool)

    if find_sugar:
        paper = np.median(nir)
        cand = ((nir < 0.8 * paper) & (nir > 0.3 * paper) &
                (ratio > 1.1 * np.median(ratio)) & ~jag)
        cand = binary_fill_holes(binary_opening(cand, iterations=3))
        lab, n = nd_label(cand)
        if n:
            sizes = [(lab == i).sum() for i in range(1, n + 1)]
            masks.append(lab == (int(np.argmax(sizes)) + 1))

    out = []
    for m in masks:
        m = clean_block_mask(m, img, min_pixels=MIN_BLOCK_PIXELS)
        if m is not None:
            out.append(m)
    return png_order(out, cube.shape[1]), img


# ---------------------------------------------------------------------------
# Build the dataset: blocks + train / validation / test split
# ---------------------------------------------------------------------------

def save_segmentation_preview(key, img, masks, levels, sugar, role, out):
    """Picture of the blocks found, same orientation as the camera PNG."""
    def to_png(a):
        return np.rot90(a, -1)
    H = img.shape[0]
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(to_png(img), cmap="gray")
    ax[0].set_title(f"{key} (850 nm)")
    lab = np.zeros(img.shape, int)
    for i, m in enumerate(masks):
        lab[m] = i + 1
    ax[1].imshow(to_png(img), cmap="gray")
    ax[1].imshow(np.ma.masked_equal(to_png(lab), 0), cmap="tab10",
                 vmin=0, vmax=10, alpha=0.55)
    for i, m in enumerate(masks):
        r, c = np.nonzero(m)
        x, y = H - 1 - r.mean(), c.mean()
        s_i = levels[i] if levels is not None else sugar
        tag = "TRAIN" if (role == "train" and i == 0) else "test"
        ax[1].text(x, y, f"#{i} {s_i}%\n{tag}", ha="center",
                   va="center", color="white", fontsize=7,
                   fontweight="bold")
    ax[1].set_title("blocks found")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "segmentation", f"{key}.png"), dpi=110)
    plt.close(fig)


def collect(root, out, ann=None):
    """Load every scan in SCANS, remove noisy bands, find the blocks and
    split their pixels into train / validation / test."""
    ann = ann or {}
    rng = np.random.default_rng(RANDOM_STATE)
    blocks = []      # list of dicts
    wl_ref = None
    os.makedirs(os.path.join(out, "segmentation"), exist_ok=True)
    log = []

    for key, (jtype, sugar, role) in SCANS.items():
        levels = list(sugar) if isinstance(sugar, (list, tuple)) else None
        folder = find_folder(root, key)
        if folder is None:
            log.append(f"[skip] folder {key} not found")
            continue
        cube, wl, how = load_scan(folder)
        cube, wl = remove_noisy_bands(cube, wl)
        if wl_ref is None:
            wl_ref = wl
        if key in ann:
            masks, img, ann_levels = masks_from_annotations(ann[key], cube, wl)
            seg = "annotated"
            if levels is not None and None not in ann_levels:
                if ann_levels != levels:
                    log.append(f"[note] {key}: using annotation labels "
                               f"{ann_levels} (SCANS order was {levels})")
                levels = ann_levels
        else:
            has_sugar = 100 in (levels or [sugar])
            masks, img = segment_blocks(cube, wl, find_sugar=has_sugar)
            seg = "auto-segmented"
        msg = (f"{key}: {jtype} {sugar} | {how} | {seg} | "
               f"{len(masks)} block(s)")
        if levels is not None and len(levels) != len(masks):
            msg += (f"  !! expected {len(levels)} blocks - check "
                    f"segmentation/{key}.png")
            masks = masks[:len(levels)]
        log.append(msg)

        save_segmentation_preview(key, img, masks, levels, sugar, role, out)

        for i, m in enumerate(masks):
            s_i = levels[i] if levels is not None else sugar
            jt_i = "sugar" if s_i == 100 else jtype
            ok = np.all(np.isfinite(cube[m]), axis=1)
            pix = cube[m][ok]
            r, c = np.nonzero(m)
            r, c = r[ok], c[ok]
            is_train = role == "train" and i == 0
            entry = dict(scan=key, block=i, jtype=jt_i, sugar=s_i,
                         split="train" if is_train else "test",
                         mean=pix.mean(axis=0), n_pix=len(pix))
            if is_train:
                # spatial validation split: bottom VAL_FRACTION rows
                cut = np.quantile(r, 1 - VAL_FRACTION)
                tr, va = pix[r < cut], pix[r >= cut]
                tr = tr[rng.choice(len(tr), min(PIXELS_PER_BLOCK, len(tr)),
                                   replace=False)]
                va = va[rng.choice(len(va),
                                   min(PIXELS_PER_BLOCK // 4, len(va)),
                                   replace=False)]
                entry["train_pix"], entry["val_pix"] = tr, va
            else:
                entry["test_pix"] = pix
                r0, r1, c0, c1 = r.min(), r.max() + 1, c.min(), c.max() + 1
                entry["crop"] = (cube[r0:r1, c0:c1].copy(),
                                 m[r0:r1, c0:c1])
            blocks.append(entry)
        del cube

    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write("\n".join(log))
    print("\n".join(log))
    return blocks, wl_ref


def stack(bl, key):
    """Stack the pixels of several blocks -> X, sugar labels, jaggery type."""
    X = np.vstack([b[key] for b in bl])
    y = np.concatenate([[b["sugar"]] * len(b[key]) for b in bl])
    t = np.concatenate([[b["jtype"]] * len(b[key]) for b in bl])
    return X, y, t


def save_tables(blocks, wl, out):
    """blocks.csv (one row per block) and spectra.csv (mean spectra)."""
    with open(os.path.join(out, "blocks.csv"), "w") as f:
        f.write("scan,block,jaggery_type,sugar_pct,split,n_pixels\n")
        for b in blocks:
            f.write(f"{b['scan']},{b['block']},{b['jtype']},{b['sugar']},"
                    f"{b['split']},{b['n_pix']}\n")
    with open(os.path.join(out, "spectra.csv"), "w") as f:
        f.write("scan,block,jaggery_type,sugar_pct,split," +
                ",".join(f"{w:.1f}" for w in wl) + "\n")
        for b in blocks:
            f.write(f"{b['scan']},{b['block']},{b['jtype']},{b['sugar']},"
                    f"{b['split']}," +
                    ",".join(f"{v:.5f}" for v in b["mean"]) + "\n")
