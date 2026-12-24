"""
sample_wfm_prostate_run10.py  —  Run 10 inference

Residual-WFM sampling (Run 07/09) using the zone-FiLM model.  The model is
built via train_wfm_prostate_run10._build_model so inference uses the exact
same architecture as training, and the mask is threaded through the forward
(handled inside WaveletFlowMatchingProstateRun10.predict_ce_t1).
"""

import argparse
import csv
import os
import pathlib
import random
import sys
import time

import nibabel as nib
import numpy as np
import torch as th
from tqdm.auto import tqdm

sys.path.append(".")
sys.path.append("..")

from guided_diffusion import dist_util, logger
from guided_diffusion.script_util import add_dict_to_argparser
from guided_diffusion.prostateloader_run08 import ProstateVolumesRun08
from guided_diffusion.wfm_prostate_run10 import WaveletFlowMatchingProstateRun10
# Same closure-based construction (create_model + attached zone-FiLM gates).
from train_wfm_prostate_run10 import _build_model


def gland_scale_factor(nc, mask, lo, hi):
    """Scale factor s = clip(g, lo, hi) / g, with g the median NC-T1W intensity
    inside the gland (mask > 0, NC-T1W > 0). Uses NC-T1W and the mask only.

    s is 1 when g already lies inside [lo, hi], or when no gland voxel exists.
    """
    nc, mask = nc.detach().cpu().numpy(), mask.detach().cpu().numpy()
    gland = (mask > 0) & (nc > 0)
    if not gland.any():
        return float("nan"), 1.0
    g = float(np.median(nc[gland]))
    return g, float(np.clip(g, lo, hi) / g)


def main():
    args = create_argparser().parse_args()

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dist_util.setup_dist(devices=args.devices)
    logger.configure(dir=args.output_dir)  # text/csv logs alongside the output,
                                            # not a stray ./results/ in the CWD

    os.makedirs(args.output_dir, exist_ok=True)

    logger.log("=" * 60)
    logger.log("WFM Prostate Sampling — Run 10 (zone-FiLM, ROI)")
    logger.log("=" * 60)
    logger.log(f"Model     : {args.model_path}")
    logger.log(f"Data dir  : {args.data_dir}")
    logger.log(f"Solver    : {args.solver}  steps={args.sampling_steps}")
    if args.gland_norm:
        logger.log(f"Gland norm: on, range [{args.gland_norm_lo}, {args.gland_norm_hi}]")
    logger.log("=" * 60)

    model = _build_model(args)
    logger.log(f"Loading checkpoint from {args.model_path}")
    sd = dist_util.load_state_dict(args.model_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.to(dist_util.dev())
    model.eval()

    wfm = WaveletFlowMatchingProstateRun10(
        num_timesteps=args.diffusion_steps,
        sigma_max=args.sigma_max,
    )

    manifest = args.manifest_file if args.manifest_file else None
    ds = ProstateVolumesRun08(
        args.data_dir,
        mode='eval', manifest_file=manifest, require_target=False,
    )

    if args.subject_id:
        n_before = len(ds.database)
        ds.database = [d for d in ds.database if d['subj'] == args.subject_id]
        if not ds.database:
            raise ValueError(
                f"--subject_id={args.subject_id!r} not found among the "
                f"{n_before} subject(s) discovered in {args.data_dir} — "
                f"check that {args.data_dir}/{args.subject_id}/ exists with "
                f"the required input files"
            )

    logger.log(f"Dataset: {len(ds)} subjects")

    dataloader = th.utils.data.DataLoader(
        ds, batch_size=1, num_workers=4, shuffle=False,
    )

    total_time = 0.0
    all_times  = []                       # pure model-forward (sampler) time per subject
    norm_rows  = []                       # per-subject gland normalization factors
    use_cuda   = th.cuda.is_available()

    for idx, batch in enumerate(tqdm(dataloader, desc="Sampling")):
        if args.num_samples > 0 and idx >= args.num_samples:
            break

        batch = {k: v.to(dist_util.dev()) if isinstance(v, th.Tensor) else v
                 for k, v in batch.items()}

        subj = batch['subj'][0] if isinstance(batch['subj'], (list, tuple)) \
               else batch['subj']

        out_subdir = pathlib.Path(args.output_dir) / subj
        out_subdir.mkdir(parents=True, exist_ok=True)

        # Gland-referenced intensity normalization (paper, Methods): the scaled
        # NC-T1W is both the conditioning input and the residual anchor. The
        # target, if present, is never read or scaled.
        scale = 1.0
        if args.gland_norm:
            g, scale = gland_scale_factor(batch['nc_t1'], batch['mask'],
                                          args.gland_norm_lo, args.gland_norm_hi)
            norm_rows.append((subj, g, scale))
            if scale != 1.0:
                batch['nc_t1'] = (batch['nc_t1'] * scale).clamp(0.0, 1.0)

        # CUDA is asynchronous: synchronise before/after so we time the actual
        # kernel execution (the sampler forward pass), not just the launch.
        if use_cuda:
            th.cuda.synchronize()
        t0 = time.time()

        output_img, target = wfm.predict_ce_t1(
            model=model, batch=batch,
            device=dist_util.dev(),
            num_steps=args.sampling_steps,
            solver=args.solver,
            progress=False,
            use_mask=args.use_mask,
        )

        if use_cuda:
            th.cuda.synchronize()
        elapsed = time.time() - t0
        total_time += elapsed
        all_times.append(elapsed)

        if scale != 1.0:
            output_img = output_img / scale     # back to the original intensity scale

        output_np = output_img[0, 0].cpu().numpy()

        # Geometry from the NC_T1 template -- not a reconstructed affine from
        # a spacing constant, which can go stale. NC_T1 is used rather than CE_T1
        # because CE_T1 is now optional at inference (it's the training
        # target, not a model input) while NC_T1 is always required; every
        # modality shares one grid centered on the NC-T1W acquisition, so
        # this is geometrically equivalent. ProstateVolumesRun08 loads via
        # nibabel.get_fdata() (confirmed in prostateloader_run08.py), so the
        # array axis order here matches the template's affine with no
        # nibabel<->sitk transpose risk.
        # ds.subj_dirs[subj], not a reconstructed args.data_dir/subj/ path:
        # the two supported --data_dir layouts (a single subject's own
        # folder, or a folder of subject subfolders) put each subject's
        # files in different places, and ProstateVolumesRun08 is the one
        # place that already knows which applies.
        tmpl_path = os.path.join(ds.subj_dirs[subj], "NC_T1.nii.gz")
        tmpl_nii = nib.load(tmpl_path)

        nib.save(nib.Nifti1Image(output_np, tmpl_nii.affine, tmpl_nii.header),
                 str(out_subdir / f"{subj}_predicted_ce_t1.nii.gz"))

        if target is not None:
            target_np = target[0, 0].cpu().numpy()
            nib.save(nib.Nifti1Image(target_np, tmpl_nii.affine, tmpl_nii.header),
                     str(out_subdir / f"{subj}_target_ce_t1.nii.gz"))

        if (idx + 1) % 10 == 0:
            logger.log(f"Processed {idx+1} subjects | "
                       f"avg {total_time/len(all_times):.3f}s/subject")

    if args.gland_norm:
        with open(pathlib.Path(args.output_dir) / "gland_norm_factors.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["subject", "gland_nc_median", "scale_factor"])
            w.writerows(norm_rows)

    # ── Timing statistics (warm-up = first subject, excluded from the average) ──
    times  = np.asarray(all_times, dtype=np.float64)
    n      = int(times.size)
    warm   = float(times[0]) if n else 0.0
    steady = times[1:] if n > 1 else times          # drop CUDA/cuDNN warm-up pass
    avg    = float(steady.mean())   if steady.size else 0.0
    med    = float(np.median(steady)) if steady.size else 0.0
    mn     = float(steady.min())    if steady.size else 0.0
    mx     = float(steady.max())    if steady.size else 0.0
    total  = float(times.sum())
    dev_name = th.cuda.get_device_name(0) if use_cuda else "CPU"

    timing_path = pathlib.Path(args.output_dir) / "timing.txt"
    with open(timing_path, "w") as f:
        f.write(f"Device           : {dev_name}\n")
        f.write(f"Sampling steps   : {args.sampling_steps}\n")
        f.write(f"Solver           : {args.solver}\n")
        f.write(f"Use mask         : {args.use_mask}\n")
        f.write(f"Total subjects   : {n}\n")
        f.write(f"Warmup subj #1   : {warm:.4f} s   (excluded from avg)\n")
        f.write(f"Avg time (s)     : {avg:.4f}      (steady-state, n={steady.size})\n")
        f.write(f"Avg time (ms)    : {avg*1000:.1f}\n")
        f.write(f"Median (s)       : {med:.4f}\n")
        f.write(f"Min / Max (s)    : {mn:.4f} / {mx:.4f}\n")
        f.write(f"Total time (s)   : {total:.2f}\n")

    logger.log("=" * 60)
    logger.log("SAMPLING COMPLETE")
    logger.log(f"Device          : {dev_name}")
    logger.log(f"Total subjects  : {n}")
    logger.log(f"Avg time/subj   : {avg:.4f}s  (warm-up {warm:.3f}s excluded; median {med:.4f}s)")
    logger.log(f"Timing written  : {timing_path}")
    logger.log(f"Results saved to: {args.output_dir}")
    logger.log("=" * 60)


def create_argparser():
    defaults = dict(
        seed=42,
        data_dir="",               # a single subject's folder, OR a folder of subject subfolders (auto-detected)
        manifest_file="",          # optional: restrict a multi-subject data_dir to these IDs (one per line)
        subject_id="",             # optional: restrict a multi-subject data_dir to just this one ID
        model_path="",
        output_dir="./results_prostate_run10/",
        devices=[0],
        num_samples=-1,
        use_mask=True,            # False -> no-mask inference (null SDF + FiLM identity)
        sampling_steps=2,         # paper setting: two Euler steps
        solver='euler',
        gland_norm=False,         # gland-referenced intensity normalization of NC-T1W
        gland_norm_lo=0.11562844477593899,  # 5th percentile of the training-set gland medians
        gland_norm_hi=0.21510649174451826,  # 95th percentile
        sigma_max=0.5,
        film_alpha=1.0,
        num_zones=3,
        hf_boost=2.0,
        hf_freq_gamma=0.5,
        dims=3,
        num_channels=64,
        num_res_blocks=2,
        num_heads=1,
        learn_sigma=False,
        use_scale_shift_norm=False,
        attention_resolutions="",
        channel_mult="1,2,2,4",   # must match training (3 downsamples for 96³ ROI)
        diffusion_steps=1000,
        noise_schedule="linear",
        rescale_learned_sigmas=False,
        rescale_timesteps=False,
        num_groups=32,
        in_channels=48,
        out_channels=8,
        bottleneck_attention=False,
        resample_2d=False,
        additive_skips=False,
        use_freq=False,
        predict_xstart=True,
        image_size=96,
        class_cond=False,
        dropout=0.0,
        use_checkpoint=False,
        resblock_updown=True,
        use_fp16=False,
        use_new_attention_order=False,
        num_head_channels=-1,
        num_heads_upsample=-1,
    )

    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
