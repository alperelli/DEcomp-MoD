<div align="center">

# DEcomp-MoD

### Direct Dual-Energy CT Material Decomposition using a Model-based Denoising Diffusion Model

**Hang Xu · Alexandre Bousse · Alessandro Perelli**

*IEEE Transactions on Radiation and Plasma Medical Sciences, 2026*

[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTRPMS.2026.3739156-00629B)](https://doi.org/10.1109/TRPMS.2026.3739156)
[![arXiv](https://img.shields.io/badge/arXiv-2507.18012-b31b1b)](https://arxiv.org/abs/2507.18012)
[![Accepted manuscript](https://img.shields.io/badge/Open%20access-Accepted%20manuscript-2ea44f)](https://eprints.gla.ac.uk/396326/2/396326.pdf)

**From dual-energy sinograms to water and bone material images, combining spectral CT physics with a diffusion prior.**

[Overview](#overview) · [Method](#method) · [Results](#results) · [Setup](#experimental-setup) · [Installation](#installation) · [Usage](#usage) · [Limitations](#limitations) · [Citation](#citation)

</div>

---

## Overview

Dual-energy CT (DECT) separates materials by exploiting the energy dependence of X-ray attenuation. Decomposing *after* image reconstruction does not account for beam hardening and propagates reconstruction errors into the material maps.

**DEcomp-MoD** estimates material images directly from DECT projection data:

- **Projection-domain decomposition.** A supervised U-Net learns the mapping from energy sinograms to material sinograms, with no explicit calibration of the decomposition function.
- **Diffusion image prior.** An unconditionally trained denoising diffusion model regularises the material images in a plug-and-play fashion.
- **Measurement consistency.** A least-squares step, solved by conjugate gradient, ties every reverse diffusion step to the measured data.
- **Decoupled training.** The two networks operate in different domains and are trained separately.

## Method

<p align="center"><img src="assets/png/framework.png" alt="DEcomp-MoD workflow" width="100%"></p>
<p align="center"><em>Learned projection-domain decomposition followed by iterative data consistency and diffusion denoising.</em></p>


The material images $x$ are estimated by solving

$$
\hat{x} = \arg\min_{x \ge 0} \; f_\theta(y, x) + \lambda R_\rho(x),
$$

where $f_\theta$ enforces consistency with the measurements $y$ through the learned decomposition $P_\theta$, and $R_\rho$ is the diffusion prior. Half-quadratic splitting separates the problem, so that each reverse step $t$ performs:

| Step | Operation |
|---|---|
| 1. Denoise | Predict the clean image $z_0^t$ from $x_t$ with the diffusion model |
| 2. Enforce data consistency | $\hat{x}^t_0 = \arg\min_{x \ge 0} \lVert P_\theta(y) - Ax \rVert_B^2 + \mu_t \lVert x - z_0^t \rVert^2$ |
| 3. Resample | Obtain $x_{t-1}$ from $\hat{x}_0^t$, mixing predicted and random noise according to $\xi$ |

Here $A$ is the CT projector, $B$ the statistical weighting, and $\mu_t = \lambda / \bar{\sigma}_t^2$.

## Results

Evaluated on synthetic DECT sinograms derived from the 2016 NIH-AAPM-Mayo Clinic Low-Dose CT Grand Challenge (526 test slices, 180 views per energy).

<p align="center"><img src="assets/png/comparison.png" alt="Qualitative comparison" width="90%"></p>
<p align="center"><em>Soft-tissue and bone decomposition: FBP, MCG diffusion, DIRECT-Net, DEcomp-MoD and ground truth, with zoomed regions and bone difference maps.</em></p>

### Quantitative comparison

| Material | Metric | FBP | MCG diffusion\* | DIRECT-Net | **DEcomp-MoD** |
|---|---|---|---|---|---|
| Water | PSNR (dB) | 20.50 ± 1.21 | 18.63 | 23.28 ± 0.91 | **29.14 ± 0.78** |
| Water | SSIM | 0.64 ± 0.02 | 0.51 | 0.79 ± 0.02 | **0.85 ± 0.01** |
| Bone | PSNR (dB) | 27.26 ± 2.10 | 19.81 | 26.67 ± 1.66 | **33.88 ± 3.68** |
| Bone | SSIM | 0.67 ± 0.06 | 0.29 | 0.75 ± 0.07 | **0.87 ± 0.06** |

\* MCG was evaluated on a single slice because of its computational cost; the other methods report mean ± standard deviation over the test set.

### Bone / soft-tissue contrast

| Method | FBP | MCG diffusion | DIRECT-Net | **DEcomp-MoD** |
|---|---|---|---|---|
| Mean CNR | 4.26 | 2.57 | 9.63 | **14.95** |

### Edge preservation

DEcomp-MoD achieves a gradient magnitude ratio of **0.967 ± 0.104** within the bone mask over 51 test slices (1 matches the ground-truth gradient magnitude).

### Robustness to the number of views

With training on 180 views and testing on 60 to 360 views at a fixed photon count, DEcomp-MoD gave an average PSNR gain of about **5 dB over DIRECT-Net** and **9 dB over FBP**.

<p align="center"><img src="assets/png/views_metrics.png" alt="PSNR and SSIM against number of views" width="85%"></p>
<p align="center"><em>PSNR and SSIM for water and bone from 60 to 360 views.</em></p>

At 60 views DIRECT-Net reaches a higher bone SSIM than DEcomp-MoD.

<details>
<summary><b>Qualitative results across view counts</b></summary>

<p align="center"><img src="assets/png/views_qualitative.png" alt="Results across view counts" width="90%"></p>
<p align="center"><em>FBP, DIRECT-Net and DEcomp-MoD from 60 to 360 views.</em></p>

</details>

### Accuracy versus sampling steps

| Sampling steps | 10 | **100 (default)** | 500 | 1000 |
|---|---|---|---|---|
| PSNR (dB) | 20.76 | **29.48** | 28.31 | 27.86 |
| SSIM | 0.72 | **0.85** | 0.85 | 0.84 |
| Time per slice (s) | 2.74 | **9.42** | 43.28 | 82.42 |

*Single-slice evaluation.*

<p align="center"><img src="assets/png/sampling_steps.png" alt="Effect of sampling steps" width="90%"></p>
<p align="center"><em>Reconstructions with 10, 100, 500 and 1000 sampling steps, and ground truth.</em></p>


## Experimental setup

Settings as reported in the paper. See [Reproducibility notes](#reproducibility-notes) for where the released scripts differ.

<p align="center"><img src="assets/png/simulation.png" alt="DECT simulation pipeline" width="70%"></p>
<p align="center"><em>Simulation of 90 / 150 kVp sinograms from mono-energetic CT images.</em></p>

<details open>
<summary><b>Data and acquisition simulation</b></summary>

| Item | Setting |
|---|---|
| Training / test data | 5,410 slices (9 patients) / 526 slices (1 patient), 256 × 256 |
| Basis materials | Water and bone, from HU thresholding |
| Geometry | 2D fan beam, 384 detector elements of 1.5 mm |
| Source–origin / source–detector distance | 1000 mm / 1500 mm |
| Sampling | Fast kVp switching, 1° interval over 360°, 180 views per energy |
| Photons per ray | 2 × 10⁶ |
| Spectra (SpekPy, 15° anode) | 90 kVp: 1.5 mm Al + 0.2 mm Cu; 150 kVp: 1.5 mm Al + 1.2 mm Cu |
| Projector | Tomosipo |

</details>

<details>
<summary><b>Training</b></summary>

| Item | Decomposition U-Net | Diffusion prior (one per material) |
|---|---|---|
| Architecture | U-Net without residual output | DDPM U-Net, attention at 16 × 16 |
| Duration | 200 epochs | 6 × 10⁵ steps |
| Batch size | 16 | 1 |
| Optimiser | Adam, 1 × 10⁻⁴, decay 0.98 every 500 steps | Adam, 2 × 10⁻⁵ |
| Loss / schedule | MSE | Linear β from 10⁻⁴ to 0.02, T = 1000 |
| Hardware | NVIDIA RTX 4090 | NVIDIA RTX 4090 |

</details>

<details>
<summary><b>Inference defaults</b></summary>

| Parameter | Value |
|---|---|
| Sampling steps | 100 |
| Conjugate-gradient iterations per step | 10 |
| Regularisation λ | 0.001 |
| Noise mixing ξ | 1.0 |

</details>

## Repository structure

```
DEcomp-MoD/
├── MD.py               # DEcomp-MoD sampling, conjugate-gradient data consistency, U-Net wrapper
├── train_unet.py       # trains the projection-domain decomposition U-Net
├── main.py             # trains the diffusion prior
├── test.py             # inference and PSNR / SSIM evaluation
├── dect_dataset.py     # sinogram / material-image datasets
├── DECT/               # spectra, NIST attenuation tables, DECT simulation
├── configs/            # aapmct_256.yml is the configuration used here
├── models/             # decomposition and diffusion networks
├── physics/            # CT projectors and FBP
├── runners/, functions/, datasets/   # diffusion training
├── guided_diffusion/, utils/         # diffusion and image utilities
└── assets/             # paper figures
```

## Installation

An NVIDIA GPU with CUDA is required for the Tomosipo / ASTRA projectors.

```bash
git clone https://github.com/alperelli/DEcomp-MoD.git
cd DEcomp-MoD
conda create -n decomp-mod python=3.8
conda activate decomp-mod
conda install -c astra-toolbox -c nvidia astra-toolbox
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version ([instructions](https://pytorch.org/get-started/locally/)).

## Usage

### 1. Prepare the data

Obtain the [2016 Low-Dose CT Grand Challenge](https://www.aapm.org/GrandChallenge/LowDoseCT/) data through The Cancer Imaging Archive and follow its licence terms. The simulation script expects 512 × 512 `.npy` slices, normalised from the HU range [-1024, 3072] to [0, 1]:

```
ddpm_AAPMCT/datasets/mono_1mm/{train,test}/*.npy
```

### 2. Simulate spectra and DECT sinograms

Before running, create `data/spectra/` and uncomment the `np.save` lines in `DECT/spectrum.py` (spectra) and `DECT/segmentation.py` (water and bone images).

```bash
mkdir -p data/spectra
cd DECT
python spectrum.py
PYTHONPATH=.. python segmentation.py --mode train
PYTHONPATH=.. python segmentation.py --mode test
cd ..
```

### 3. Train the decomposition U-Net (once per material)

```bash
python train_unet.py --material water
python train_unet.py --material bone
```

Checkpoints are written to `ddpm_AAPMCT/logs/<material>_1mm_180_unet_tomo/`.

### 4. Train the diffusion priors (once per material)

Set `data.category` in `configs/aapmct_256.yml` to `water_1mm_rec_tomo` or `bone_1mm_rec_tomo`, with images in `ddpm_AAPMCT/datasets/<category>/{train,test}/`, then run:

```bash
python main.py --config aapmct_256.yml --exp ddpm_AAPMCT --doc water_1mm_diffusion_256_tomo --ni
```

> **Warning:** with `--ni`, an existing log folder of the same name is deleted. Use `--resume_training` to continue a run.

### 5. Run inference and evaluate

Set `material` in `test.py`, then run:

```bash
python test.py
```

The script loads `ckpt_200.pth` of the U-Net and `ckpt.pth` of the diffusion prior, and reports PSNR and SSIM for DEcomp-MoD and FBP.

Trained weights and data are not included in this repository.

## Reproducibility notes

The released scripts differ from the paper in the following ways. Check these before comparing numbers.

| Topic | Paper | Released code |
|---|---|---|
| Data consistency | Statistically weighted by B | Unweighted; FBP is used in place of the transpose Aᵀ |
| Segmentation thresholds | 100 / 1500 HU | `Ts = 200`, `Tb = 600` in `DECT/segmentation.py` |
| U-Net training | 200 epochs | `n_epochs = 500` in `train_unet.py` |
| Diffusion training | Batch size 1, 6 × 10⁵ steps | `batch_size: 4`; stop the run at the desired step |
| Evaluation | 526 test slices | `test.py` evaluates indices 330 to 380 |
| Geometry | Dimensions in mm | `physics/tomo.py` uses its own volume and total detector sizes |

The `*_rec_tomo` material images used for diffusion training and testing are not generated by the released scripts and need to be prepared separately.

## Limitations

- All experiments use physics-based **simulations**; validation on raw scanner, phantom and clinical data remains to be done.
- Reference material maps come from HU thresholding, so segmentation errors can affect both training and evaluation.
- Each material has an independent diffusion prior; a joint multi-material prior is not modelled.
- The decomposition U-Net requires reference material images for supervised training.

> **Research use only.** This work is not a medical device and is not intended for clinical decision-making.

## Citation

If you use this work, please cite:

```bibtex
@article{xu2026decompmod,
  title   = {Direct Dual-Energy {CT} Material Decomposition using Model-based Denoising Diffusion Model},
  author  = {Xu, Hang and Bousse, Alexandre and Perelli, Alessandro},
  journal = {IEEE Transactions on Radiation and Plasma Medical Sciences},
  year    = {2026},
  doi     = {10.1109/TRPMS.2026.3739156}
}
```

## Acknowledgements

This work was supported by the Royal Academy of Engineering under the RAEng / Leverhulme Trust Research Fellowships programme (LTRF-2324-20-160) and by the French National Research Agency (ANR-20-CE45-0020).

## Copyright

Copyright © 2025–2026 Hang Xu, Alexandre Bousse and Alessandro Perelli. See [COPYRIGHT](COPYRIGHT). Third-party components are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contact

**Alessandro Perelli**, School of Cardiovascular and Metabolic Health, University of Glasgow (corresponding author). Questions and bug reports are welcome through GitHub Issues.
