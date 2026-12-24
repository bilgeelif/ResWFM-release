# Competing methods: implementation details

All methods were trained on the same data split as WFM and ResWFM (452 training,
57 validation and 57 test subjects) and evaluated on the same 160×160×32 grid.
Only the settings used for the paper are listed here; the code of these methods
belongs to the original authors.

| | Pix2Pix | DCE-Diff | AAD-DCE | T1C-RFlow |
|---|---|---|---|---|
| Based on | Huang et al., *Radiology* 2025 | Kumar M. et al., CVPR Workshops 2024 | Bharti et al., ICASSP 2025 | Eidex et al., *Biomed. Phys. Eng. Express* 2026 |
| Type | 2D conditional GAN | 2D conditional DDPM (pixel space) | 2D conditional GAN | 3D latent rectified flow |
| Inputs | NC-T1W, T2W, DWI, ADC | NC-T1W, T2W, DWI, ADC | NC-T1W, T2W, ADC (no DWI) | NC-T1W, T2W, DWI, ADC |
| Network | U-Net generator with ImageNet-pretrained RegNetY encoder; multi-scale PatchGAN discriminator | Conditional diffusion U-Net | Residual CNN generator; discriminator with global and local gland-region attention | Three-level 3D velocity U-Net trained from scratch; frozen pretrained variational autoencoder |
| Losses | Adversarial, L1, SSIM | Diffusion (noise prediction) | Adversarial, L1 | Latent velocity |
| Optimizer | Adam | AdamW | Adam | AdamW, weight decay 1e-2 |
| Batch size | 8 | 8 | 8 | 16 |
| Learning rate | 5e-5, cosine decay to 1e-8 | 3e-5, linear decay to zero over 100,000 iterations | 2e-4, linear decay over the last 50 epochs | 1e-4, constant |
| Training length | Stopped at epoch 335 | Ended at 37,000 iterations | 100 epochs | 400 epochs |
| Checkpoint | Epoch 154, one of the two checkpoints retained by validation SSIM | Lowest validation diffusion loss | Highest validation PSNR (epoch 62) | Lowest validation latent-velocity L1 error (epoch 104) |
| Sampling | Single pass | 100 ancestral steps, exponential-moving-average weights | Single pass | 50 steps |

Notes

- **T1C-RFlow:** the original model targets brain MRI. The velocity U-Net was
  reduced to three levels to fit the shallower latent of the 160×160×32 input.
- **AAD-DCE:** the attention map is not derived from a prostate mask at
  inference, so no mask is needed.
- **WFM:** same backbone as ResWFM with 40 input channels, no masks, a constant
  learning rate of 3e-5, the 95,000-iteration checkpoint and two Euler steps.
  Code: https://github.com/yalcintur/WFM
- **ResDCE-Diff** was not included because it pairs non-contrast images with
  specific phases of multi-phase DCE acquisitions.
