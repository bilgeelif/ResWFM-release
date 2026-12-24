# External validation on PROSTATEx

The external evaluation uses 346 studies of the public
[PROSTATEx collection](https://doi.org/10.7937/K9TCIA.2017.MURS5CL)
(The Cancer Imaging Archive). No PROSTATEx data were used for training. The
images are not redistributed here; download them from TCIA.

[`prostatex_studies.csv`](prostatex_studies.csv) lists the studies and their DCE
group: Skyra (2D protocol, n = 320), Trio (3D protocol, n = 24) and other
(n = 2).

## Preprocessing

The steps match the in-house pipeline:

1. One pre-contrast frame (NC-T1W) and one post-contrast frame (CE-T1W) were
   selected by a radiologist from each dynamic series. Axial T2W, ADC and the
   highest-b-value DWI volume complete the inputs.
2. All volumes are reoriented to LPS and resampled once to 160×160×32 voxels at
   1×1×3 mm, parallel to the NC-T1W slices and centered on NC-T1W. No
   registration is applied.
3. NC-T1W and CE-T1W share the 0.1–99.9 percentile window of NC-T1W. T2W, ADC
   and DWI each use their own 0.1–99.9 percentile window. All are scaled to
   [0, 1].
4. Zone masks come from an automatic T2W zonal segmentation network, without
   manual revision. Labels must be 0 = background, 1 = TZ, 2 = PZ.
5. The DCE slab often does not cover the whole gland, so region metrics are
   limited to voxels with NC-T1W signal.

## Gland-referenced intensity normalization

After step 3, the gland is much darker in Skyra studies than in the in-house
training data. ResWFM adds its predicted residual in absolute intensity units
and is sensitive to this shift. With `--gland_norm=True`, the sampler:

1. computes `g`, the median NC-T1W intensity inside the gland mask;
2. sets `s = clip(g, 0.1156, 0.2151) / g`, where the limits are the 5th and 95th
   percentiles of `g` over the in-house training set (`s = 1` inside the range);
3. runs ResWFM on `min(s · NC-T1W, 1)`;
4. divides the prediction by `s`.

Only NC-T1W and the mask are used. The normalization was introduced after the
external evaluation had shown this sensitivity, and it was applied to ResWFM
only. If you train on your own data, recompute the limits and pass them as
`--gland_norm_lo` and `--gland_norm_hi`.

## Results (n = 346, mean ± SD)

WV = whole volume, WG = whole gland, TZ = transition zone, PZ = peripheral zone.
PSNR is in dB; bold marks the best mean.

| Method | WV PSNR | WV SSIM | WG PSNR | WG SSIM | TZ PSNR | TZ SSIM | PZ PSNR | PZ SSIM | WG MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pix2Pix | 22.37 ± 1.53 | 0.777 ± 0.040 | 24.27 ± 3.44 | 0.454 ± 0.105 | 23.77 ± 3.40 | 0.432 ± 0.108 | 26.12 ± 4.06 | 0.503 ± 0.122 | 0.051 ± 0.024 |
| DCE-Diff | 22.21 ± 1.36 | 0.690 ± 0.052 | 22.29 ± 2.89 | 0.315 ± 0.088 | 21.61 ± 2.84 | 0.284 ± 0.090 | 24.52 ± 3.25 | 0.383 ± 0.103 | 0.061 ± 0.025 |
| T1C-RFlow | 19.84 ± 0.90 | 0.716 ± 0.047 | 15.91 ± 2.98 | 0.284 ± 0.096 | 15.07 ± 3.19 | 0.258 ± 0.105 | 18.78 ± 3.82 | 0.334 ± 0.116 | 0.132 ± 0.047 |
| AAD-DCE | 16.76 ± 1.24 | 0.622 ± 0.091 | 15.47 ± 1.47 | 0.334 ± 0.070 | 15.26 ± 1.49 | 0.332 ± 0.074 | 15.99 ± 1.79 | 0.338 ± 0.085 | 0.162 ± 0.029 |
| WFM | **23.50** ± 1.28 | 0.803 ± 0.035 | 22.49 ± 2.46 | 0.460 ± 0.071 | 21.87 ± 2.51 | 0.441 ± 0.077 | 24.30 ± 2.66 | 0.499 ± 0.083 | 0.063 ± 0.020 |
| ResWFM (with normalization) | 21.29 ± 1.76 | **0.861** ± 0.027 | **28.83** ± 3.84 | **0.696** ± 0.082 | **28.37** ± 3.84 | **0.679** ± 0.085 | **30.48** ± 4.11 | **0.733** ± 0.084 | **0.033** ± 0.023 |
| ResWFM (without normalization) | 20.80 ± 0.88 | 0.756 ± 0.053 | 17.34 ± 1.79 | 0.391 ± 0.097 | 16.57 ± 1.96 | 0.371 ± 0.103 | 19.59 ± 1.82 | 0.426 ± 0.107 | 0.126 ± 0.027 |

In Skyra studies, normalization raised WG SSIM by 0.330 and WG PSNR by 12.53 dB.
In Trio studies, WG SSIM did not change significantly and WG PSNR fell by
1.46 dB. On the in-house test set, normalization was non-inferior for all eight
PSNR and SSIM metrics.

## Reproducing the evaluation

```bash
python scripts/sample_wfm_prostate_run10.py --gland_norm=True \
    --data_dir=<prepared PROSTATEx folder> --model_path=<checkpoint> \
    --output_dir=results_prostatex/ <architecture flags, see README>

python scripts/evaluate_reswfm.py --pred_dir results_prostatex/ \
    --data_dir <prepared PROSTATEx folder> --restrict_to_nc_coverage \
    --output_csv prostatex_metrics.csv
```
