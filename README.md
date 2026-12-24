# ResWFM: Zone-Aware Residual Wavelet Flow Matching for Contrast-Enhanced Prostate MRI Synthesis

Code for the paper *Beyond Whole-Volume Similarity: Zone-Aware Wavelet Flow Matching for Contrast-Enhanced Prostate MRI Synthesis*.

Building on Wavelet Flow Matching ([WFM](https://github.com/yalcintur/WFM)), we introduce **ResWFM**, which synthesizes a static contrast-enhanced T1-weighted (CE-T1W) prostate volume from non-contrast multiparametric MRI. ResWFM uses non-contrast T1-weighted (NC-T1W) MRI as an anchor and learns the enhancement residual in the 3D Haar wavelet domain. Zone-aware feature modulation and a frequency-graded, zone-weighted training objective tailor it to prostate anatomy.

WFM and ResWFM are complementary: WFM needs no prostate masks and gives the higher whole-volume PSNR, while ResWFM needs gland and zone masks and gives the higher whole-gland and zonal PSNR and SSIM. Both take about 0.1 s per subject with two Euler steps.

## Architecture

<p align="center">
  <img src="docs/figures/reswfm_architecture.png" alt="ResWFM architecture showing wavelet-domain conditioning, residual flow prediction, Euler integration, inverse wavelet reconstruction, and addition to the NC-T1W anchor." width="100%">
</p>

ResWFM transforms four conditioning modalities (T2W, NC-T1W, ADC, and DWI) and the whole-gland signed distance function (SDF) into the 3D Haar wavelet domain. These features are concatenated with the flow state x_t to form a 48-channel input to a 3D U-Net velocity network with approximately 81.5 million parameters. The flow starts from a zero source (x_0 = 0), rather than random noise or the modality-mean source used in WFM. Two Euler steps integrate the predicted velocity to obtain the wavelet-domain endpoint x̂_1. The inverse DWT reconstructs the predicted enhancement residual Δ̂, which is added to the NC-T1W anchor to produce the synthesized CE-T1W volume. Zone-FiLM conditions encoder features on one-hot background (BG), transition-zone (TZ), and peripheral-zone (PZ) labels at each of the four downsampling stages. This modulation is applied alongside the frequency-graded, zone-weighted training objective.

## Qualitative results

<p align="center">
  <img src="docs/figures/reswfm_visual_results.png" alt="Qualitative comparison across three test cases. Columns left to right: T2W with lesion contour and arrow, NC-T1W, reference CE-T1W, ResWFM, WFM, AAD-DCE, DCE-Diff, Pix2Pix, T1C-RFlow." width="100%">
</p>

Three representative lesion-containing test cases (rows). From left to right: T2W (green lesion contour and arrow), NC-T1W, reference CE-T1W, and synthesized CE-T1W images from ResWFM, WFM, AAD-DCE, DCE-Diff, Pix2Pix, and T1C-RFlow. The panels illustrate gland-wide enhancement patterns and signal appearance near the marked lesions relative to the reference. 

### Inference efficiency

Inference time was measured on an NVIDIA L4 GPU and is reported as the mean per-subject time across the test set.

| Model | Inference configuration | Parameters (M) | Avg. time (s/subject) |
|---|---|---:|---:|
| Pix2Pix | 2D, single-pass | 61.40 | 0.72 |
| AAD-DCE | 2D, single-pass | 11.38 | 0.35 |
| DCE-Diff | 100-step DDPM | 73.93 | 85.2 |
| T1C-RFlow | 50-step RFlow | 44.26† | 1.39 |
| WFM | 2-step Euler | 81.52 | 0.11 |
| **ResWFM (proposed)** | **2-step Euler** | **81.54** | **0.12** |

† T1C-RFlow additionally uses a frozen, pretrained MAISI variational
autoencoder (20.94M parameters) for latent encoding/decoding, not included
in the trainable parameter count shown.

### In-house test set (57 subjects)

Mean values. WV = whole volume, WG = whole gland, TZ = transition zone, PZ = peripheral zone.

| Method | WV PSNR | WV SSIM | WG PSNR | WG SSIM | TZ SSIM | PZ SSIM | WG MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pix2Pix | 20.45 | 0.745 | 16.28 | 0.405 | 0.409 | 0.395 | 0.1235 |
| DCE-Diff | 20.82 | 0.735 | 16.29 | 0.379 | 0.379 | 0.374 | 0.1241 |
| T1C-RFlow | 20.39 | 0.722 | 16.64 | 0.427 | 0.437 | 0.404 | 0.1191 |
| AAD-DCE | 20.82 | 0.781 | 17.80 | 0.498 | 0.498 | 0.495 | 0.1038 |
| WFM | **22.67** | **0.812** | 18.29 | 0.522 | 0.526 | 0.511 | 0.0985 |
| **ResWFM** | 21.42 | 0.789 | **19.18** | **0.596** | **0.604** | **0.579** | **0.0895** |

Regional SSIM is a masked SSIM: the 7×7×7 SSIM map of the whole volume, averaged over the voxels of the region. Earlier versions of this README listed higher regional SSIM values (for example, WG 0.761) computed with a different, bounding-box definition. The model outputs are the same.

<p align="center">
  <img src="docs/figures/benchmark_inhouse.png" alt="PSNR and SSIM of all methods on the in-house test set for the whole volume, whole gland, transition zone and peripheral zone, with paired differences." width="85%">
</p>

### External validation on PROSTATEx (346 studies)

Mean values. "Normalization" is the gland-referenced intensity normalization applied at inference (`--gland_norm=True`).

| Method | WV PSNR | WV SSIM | WG PSNR | WG SSIM | TZ PSNR | TZ SSIM | PZ PSNR | PZ SSIM | WG MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pix2Pix | 22.37 | 0.777 | 24.27 | 0.454 | 23.77 | 0.432 | 26.12 | 0.503 | 0.051 |
| DCE-Diff | 22.21 | 0.690 | 22.29 | 0.315 | 21.61 | 0.284 | 24.52 | 0.383 | 0.061 |
| T1C-RFlow | 19.84 | 0.716 | 15.91 | 0.284 | 15.07 | 0.258 | 18.78 | 0.334 | 0.132 |
| AAD-DCE | 16.76 | 0.622 | 15.47 | 0.334 | 15.26 | 0.332 | 15.99 | 0.338 | 0.162 |
| WFM | **23.50** | 0.803 | 22.49 | 0.460 | 21.87 | 0.441 | 24.30 | 0.499 | 0.063 |
| ResWFM (with normalization) | 21.29 | **0.861** | **28.83** | **0.696** | **28.37** | **0.679** | **30.48** | **0.733** | **0.033** |
| ResWFM (without normalization) | 20.80 | 0.756 | 17.34 | 0.391 | 16.57 | 0.371 | 19.59 | 0.426 | 0.126 |

With gland-referenced intensity normalization at inference, ResWFM had the highest PSNR and SSIM in the whole gland and both zones (WG: 28.83 dB and 0.696), and WFM had the highest whole-volume PSNR (23.50 dB). Without normalization, ResWFM reached only 17.34 dB and 0.391 in the whole gland. See [`docs/PROSTATEX.md`](docs/PROSTATEX.md) for standard deviations, the preprocessing and the study list.

<p align="center">
  <img src="docs/figures/external_prostatex.png" alt="Whole-gland SSIM and PSNR on PROSTATEx, and gland enhancement against NC-T1W intensity." width="85%">
</p>

Training settings of the competing methods are in [`docs/COMPETING_METHODS.md`](docs/COMPETING_METHODS.md).

## Installation

```bash
git clone https://github.com/bilgeelif/ResWFM-release.git
cd ResWFM-release
pip install -r requirements.txt
```

Requires Python 3.10+, PyTorch 2.0+. A GPU is strongly recommended for
training; two-step inference is fast enough to run on CPU for
a single case.

## Inference

Generate a CE-T1W prediction from a trained checkpoint and a folder of
NIfTI inputs.

```bash
python scripts/sample_wfm_prostate_run10.py \
    --data_dir=<one subject's folder, OR a folder of subject folders> \
    --model_path=<path to a trained checkpoint> \
    --output_dir=results/ \
    --sampling_steps=2 --solver=euler \
    --dims=3 --num_channels=64 --num_res_blocks=2 --num_heads=1 \
    --learn_sigma=False --use_scale_shift_norm=False --attention_resolutions= \
    --channel_mult=1,2,2,4,4 --num_groups=32 --in_channels=48 --out_channels=8 \
    --bottleneck_attention=False --resample_2d=False --additive_skips=False \
    --use_freq=False --predict_xstart=True --image_size=160 --class_cond=False \
    --dropout=0.0 --use_checkpoint=False --resblock_updown=True --use_fp16=False \
    --use_new_attention_order=False --num_head_channels=-1 --num_heads_upsample=-1
```

- **`--model_path`**: a trained checkpoint. See
  [Data and Pretrained Weights](#data-and-pretrained-weights), or train your
  own (see [Training](#training) below).
- **`--data_dir`**: either one subject's own folder, or a folder containing
  several subject folders — auto-detected from what's actually there, no
  flag needed to choose between them. The same command runs a single
  subject or a whole batch; only this path changes. Each subject folder
  must contain the files listed in
  [Data format](#data-format-expected-input-contract) below.
- `--subject_id=<ID>` / `--manifest_file=<path>` are optional filters to
  restrict a multi-subject `--data_dir` to a subset — neither is required
  for ordinary use.

- `--gland_norm=True` turns on gland-referenced intensity normalization. Use
  it when the gland is much darker or brighter in NC-T1W than in the training
  data, for example with another scanner. It is off by default. See
  [`docs/PROSTATEX.md`](docs/PROSTATEX.md).

See [`inference/README.md`](inference/README.md) for the full explanation
of input requirements and output files.

## Training

Training needs a full dataset with train/val/test manifests, unlike
inference above:

```bash
export RESWFM_DATA_DIR=/path/to/your/dataset
export RESWFM_SPLIT_DIR=/path/to/your/split/manifests

bash run_reswfm.sh sanitycheck   # 10 iterations, smoke test
bash run_reswfm.sh train         # full training run
bash run_reswfm.sh resume        # resume from the latest checkpoint
bash run_reswfm.sh sample_test   # inference on the test manifest
bash run_reswfm.sh eval_test     # paper metrics: whole volume, WG, TZ, PZ
```

Each subject folder must contain the files listed in
[Data format](#data-format-expected-input-contract) below, including
`CE_T1.nii.gz` (the training target — not optional here, unlike at
inference). Run all commands from the repository root.

## Evaluation

```bash
python scripts/evaluate_reswfm.py --pred_dir results/ \
    --data_dir <folder of subject folders> --output_csv metrics.csv
```

This computes the metrics exactly as defined in the paper. It needs
`CE_T1.nii.gz` to have been present at inference, so that the target was
written next to each prediction.

## Data format (expected input contract)

```
<subject_dir>/T2.nii.gz
<subject_dir>/ADC.nii.gz
<subject_dir>/DWI.nii.gz
<subject_dir>/NC_T1.nii.gz
<subject_dir>/CE_T1.nii.gz      # required for training; optional at inference (never fed to the model)
<subject_dir>/mask.nii.gz       # 0=background, 1=TZ, 2=PZ
```

NC_T1 and CE_T1 must be normalized with **NC_T1's own** foreground intensity
window applied to both (never a window derived from CE_T1, which is
unavailable at inference time) — this is required by the residual
formulation, not a preprocessing convenience.

## Data and Pretrained Weights

- **Data:** The model was developed on an in-house prostate MRI dataset. The data are not available yet; a link will be added here once their release is approved. PROSTATEx is public (see [`docs/PROSTATEX.md`](docs/PROSTATEX.md)).
- **Preprocessing:** The preprocessing pipeline for converting raw imaging data into the model's expected input format is not included. Refer to [`inference/README.md`](inference/README.md) for the required input specifications.
- **Pretrained weights:** Not available yet. The weights will be made publicly available, and a link will be added here.
- **Training:** To train the model on your own dataset, follow the training instructions provided in this repository.

The repository provides the implementation and inference workflow. Running inference requires a trained checkpoint and input volumes that conform to the specified data format.

## Repository structure

```
ResWFM-release/
├── docs/                      Competing methods, PROSTATEx evaluation, figures
├── guided_diffusion/          Model, losses, Zone-FiLM, data loader
├── DWT_IDWT/                  3D Haar DWT/IDWT (CC BY-NC-SA 4.0, see below)
├── scripts/                   Train / sample (inference) / evaluate entry points
├── inference/                 Inference guide
├── run_reswfm.sh              Genericized train/sample/eval driver script
├── requirements.txt
└── LICENSE, THIRD_PARTY_NOTICES.md, DWT_IDWT/LICENSE
```

## License and third-party notices

This repository is **dual-licensed**:

- Everything except `DWT_IDWT/` is **MIT** (see `LICENSE`).
- `DWT_IDWT/` (the Haar DWT/IDWT implementation) is **CC BY-NC-SA 4.0**
  (Adobe Inc.), **non-commercial only** — see `DWT_IDWT/LICENSE`.

See `THIRD_PARTY_NOTICES.md` for the full explanation and attribution
chain.

## Citation

```bibtex
@article{gok2026reswfm,
    title   = {Beyond Whole-Volume Similarity: Zone-Aware Wavelet Flow Matching for Contrast-Enhanced Prostate MRI Synthesis},
    author  = {Gok, Elif Bilge and Tasci, Muhammed Enes and Aktas, Halil Ertugrul and Tur, Yalcin and Hamdan, Emadeldeen and Bol, Fergan and Taflan, Sitki Safa and Akpinar, Mehmet Eralp and Vural, Ali Berke and Bejar, Andrea Mia and Keles, Elif and Kalaycioglu, Bora and Patel, Hiten and Murphy, Adam and Miller, Frank H. and Savas, Hatice and Cetin, Ahmet Enis and Durak, Gorkem and Bagci, Ulas},
    year    = {2026},
    note    = {Manuscript in preparation}
}
```
