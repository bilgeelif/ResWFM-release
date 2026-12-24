"""
evaluate_reswfm.py -- metrics with the definitions used in the ResWFM paper.

Reads the output of sample_wfm_prostate_run10.py and the zone masks:

  <pred_dir>/<ID>/<ID>_predicted_ce_t1.nii.gz
  <pred_dir>/<ID>/<ID>_target_ce_t1.nii.gz
  <data_dir>/<ID>/mask.nii.gz                 (0=background, 1=TZ, 2=PZ)

Definitions (intensities in [0, 1], data range 1.0, no per-volume rescaling):
  WV PSNR / MAE        voxels with target > 0
  WV SSIM              7x7x7 sliding window over the whole volume
  WG/TZ/PZ PSNR / MAE  voxels inside the region mask
  WG/TZ/PZ SSIM        masked SSIM: the 7x7x7 SSIM map of the whole volume,
                       averaged over the voxels of the region mask

WV = whole volume, WG = whole gland (TZ + PZ).

Usage:
  python scripts/evaluate_reswfm.py --pred_dir results/ --data_dir data/ \
      --output_csv metrics.csv

--restrict_to_nc_coverage limits WG/TZ/PZ to voxels with NC_T1 > 0. Use it when
the T1 slab does not cover the whole gland, as in PROSTATEx.
"""

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from skimage.metrics import structural_similarity

WIN = 7
PAD = WIN // 2
REGIONS = {
    "WG": lambda m: m > 0,
    "TZ": lambda m: m == 1,
    "PZ": lambda m: m == 2,
}
METRICS = ["WV_PSNR", "WV_SSIM", "WV_MAE"] + [
    f"{r}_{m}" for r in REGIONS for m in ("PSNR", "SSIM", "MAE")]


def load(path):
    vol = nib.load(str(path)).get_fdata(dtype=np.float32)
    return np.nan_to_num(vol, nan=0.0, posinf=1.0, neginf=0.0)


def psnr_mae(pred, target):
    if target.size == 0:
        return float("nan"), float("nan")
    mse = float(np.mean((pred - target) ** 2))
    psnr = 10 * np.log10(1.0 / mse) if mse > 1e-10 else 100.0
    return psnr, float(np.mean(np.abs(pred - target)))


def evaluate_case(pred, target, mask, coverage=None):
    """Return all metrics for one case. `coverage` optionally restricts the regions."""
    out = {}
    out["WV_SSIM"], ssim_map = structural_similarity(
        target, pred, data_range=1.0, win_size=WIN, channel_axis=None,
        gaussian_weights=False, use_sample_covariance=True, full=True)
    fg = target > 0
    out["WV_PSNR"], out["WV_MAE"] = psnr_mae(pred[fg], target[fg])

    # SSIM windows are incomplete within PAD voxels of the volume border.
    inner = np.zeros(target.shape, bool)
    inner[PAD:-PAD, PAD:-PAD, PAD:-PAD] = True
    for name, select in REGIONS.items():
        roi = select(mask)
        if coverage is not None:
            roi = roi & coverage
        out[f"{name}_PSNR"], out[f"{name}_MAE"] = psnr_mae(pred[roi], target[roi])
        valid = roi & inner
        out[f"{name}_SSIM"] = float(ssim_map[valid].mean()) if valid.any() else float("nan")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--data_dir", required=True, help="folder with <ID>/mask.nii.gz")
    p.add_argument("--output_csv", default="metrics.csv")
    p.add_argument("--restrict_to_nc_coverage", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    rows, skipped = [], []
    for pred_path in sorted(Path(args.pred_dir).glob("*/*_predicted_ce_t1.nii.gz")):
        sid = pred_path.parent.name
        target_path = pred_path.with_name(f"{sid}_target_ce_t1.nii.gz")
        # data_dir may also be one subject's own folder, as in the sampler
        subj = data_dir / sid if (data_dir / sid).is_dir() else data_dir
        if not target_path.is_file() or not (subj / "mask.nii.gz").is_file():
            skipped.append(sid)
            continue
        pred, target = load(pred_path), load(target_path)
        mask = np.rint(load(subj / "mask.nii.gz")).astype(np.uint8)
        if not pred.shape == target.shape == mask.shape:
            sys.exit(f"{sid}: shape mismatch {pred.shape} {target.shape} {mask.shape}")
        cov = load(subj / "NC_T1.nii.gz") > 0 if args.restrict_to_nc_coverage else None
        rows.append({"subject": sid, **evaluate_case(pred, target, mask, cov)})

    if skipped:
        print(f"WARNING: skipped {len(skipped)} case(s) without target or mask: "
              f"{', '.join(skipped[:10])}")
    if not rows:
        sys.exit("No case could be evaluated.")

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, ["subject"] + METRICS)
        w.writeheader()
        w.writerows(rows)

    print(f"Cases: {len(rows)}   (mean +/- SD)")
    for m in METRICS:
        v = np.array([r[m] for r in rows], float)
        print(f"  {m:8s} {np.nanmean(v):8.4f} +/- {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.4f}")
    print(f"Per-case metrics: {out_csv}")


if __name__ == "__main__":
    main()
