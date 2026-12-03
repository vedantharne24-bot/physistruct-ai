# PhysiStruct AI: Physics-Informed Implicit Neural Representations for Non-Destructive 3D Micro-Fracture Reconstruction

*Draft. Numbers are from the test split (2D: 20 specimens; 3D: 15 specimens; E4/E6: 5 specimens; E8 and E9: 3 × 10 unseen specimens; E10: 20 specimens).*

## Abstract

Micro-cracks inside engineering materials are a precursor of structural failure, but they can only be seen non-destructively. X-ray computed tomography (CT) can reveal them, yet full scans need hundreds of projections, which is slow and costly and imposes a high dose. With few projections, classical reconstruction produces streak artifacts that hide thin cracks.

We present PhysiStruct, a physics-informed implicit neural representation (INR) for sparse-view CT of cracked specimens. A coordinate network with a multi-resolution grid encoding represents the attenuation field. It is fitted to each specimen's own measurements through a differentiable Beer–Lambert forward model with a Poisson photon-noise likelihood, and regularized by priors that encode known material physics: non-negative attenuation, piecewise homogeneity, a small set of material phases, and zero attenuation outside the specimen. No training data is required. On synthetic 2D and 3D specimens with realistic cracks, PhysiStruct is the most accurate training-free method at sparse views. At 16 views, 2D crack Dice (1-px tolerance) is 0.864 vs 0.785 for the best tuned baseline (p < 10⁻⁵). At 8 views in 3D it is 0.883 vs 0.803 (n = 15, p < 10⁻³). It also gives the best 2D image quality of all training-free methods at every view count. A supervised U-Net trained on 2,000 labelled specimens from the same generator is more accurate in distribution (0.973 at 16 views), but it collapses under unseen noise (0.099) and on an unfamiliar material (0.03). A hybrid warm-starts the neural field from the U-Net and then applies the physics fit. It is the best method at 8 views (0.838) and the most robust learned method under distribution shift. The χ² misfit between a reconstruction and its own scan needs no ground truth, and it flags every U-Net failure on the unfamiliar material (χ² ≈ 200–500 vs ≈ 1 for PhysiStruct). We also characterize the limits: 1-pixel cracks at very sparse views, and crack segmentation in textured materials.

## 1. Introduction

- Motivation: failure from internal micro-cracks (aerospace, additive manufacturing, civil structures).
- Non-destructive testing and CT. Why sparse views matter: time, cost, dose, throughput.
- The problem: few views make reconstruction ill-posed. Streaks from filtered back-projection (FBP) mask thin, low-contrast cracks.
- Idea: a continuous neural field fitted to measurements (no training set), plus physics knowledge to fill in what the measurements leave undetermined.
- Contributions:
  1. A physics-informed INR for crack reconstruction: Beer–Lambert forward model, Poisson likelihood, and TV, material-phase and support priors.
  2. A reproducible benchmark of synthetic cracked specimens in 2D and 3D, with strict protocols (no inverse crime, val/test separation, tuned baselines).
  3. An evaluation of thin-structure recovery (crack Dice with tolerance, Chamfer distance, detection rate vs crack width), with ablations of each physics component.
  4. An honest comparison with supervised U-Nets trained on 2,000 labelled specimens, and PhysiStruct-Hybrid, which combines a learned prior with the physics fit.
  5. A distribution-shift study (new crack patterns, a new material, a new specimen shape), and a label-free trust check based on measurement consistency.
  6. Two practical upgrades for inspection: a texture-aware crack detection mode, and an automatic crack report (count, length, width, orientation) that is checked against the ground truth.

## 2. Related work

- **Classical CT reconstruction:** FBP (Kak & Slaney, 1988); algebraic methods such as SART (Andersen & Kak, 1984) and SIRT; TV-regularized sparse-view CT (Sidky & Pan, 2008), building on total variation denoising (Rudin, Osher & Fatemi, 1992).
- **Discrete tomography:** DART (Batenburg & Sijbers, 2011) exploits a known small set of gray values. Our material-phase prior is a soft, differentiable counterpart inside a neural field.
- **Implicit neural representations:** NeRF (Mildenhall et al., 2020); Fourier features and spectral bias (Tancik et al., 2020); SIREN (Sitzmann et al., 2020); multi-resolution grid/hash encodings, Instant-NGP (Müller et al., 2022).
- **INRs for CT:** NeRP (Shen, Pauly & Xing, 2022), NAF (Zha et al., 2022), SAX-NeRF (Cai et al., 2024). These address general CT quality; we target thin cracks and add crack-specific priors and metrics.
- **Physics-informed learning:** PINNs (Raissi, Perdikaris & Karniadakis, 2019). Here physics enters through the measurement model and material constraints rather than a PDE residual.
- **Supervised post-processing:** FBPConvNet (Jin et al., 2017) trains a residual U-Net (Ronneberger, Fischer & Brox, 2015) to remove streaks from sparse-view FBP. It needs labelled pairs and is not tied to the measurements at test time. We use it as the supervised baseline and as the prior of our hybrid.

## 3. Method

### 3.1 Forward model

- Parallel-beam geometry. A ray at angle θ and detector coordinate t has direction **d** = (cos θ, sin θ), normal **n** = (−sin θ, cos θ), and points **x**(s) = t**n** + s**d**. In 3D, a detector row coordinate v is added along the rotation axis.
- The line integral is
  $$p(\theta, t) = \int \mu(\mathbf{x}(s))\,ds \approx \sum_k \mu(\mathbf{x}_k)\,\Delta s.$$
  It uses stratified random offsets during training, which gives an unbiased estimate.
- Measurement (Beer–Lambert with photon counting):
  $$I \sim \mathrm{Poisson}(I_0 e^{-p}), \qquad p_{\text{meas}} = -\ln(I / I_0).$$

### 3.2 Neural field

- μ_θ(**x**) = Softplus(MLP(γ(**x**))). The Softplus output makes non-negative attenuation a hard constraint.
- γ is a multi-resolution dense feature grid: 8 levels from 16² to 512² in 2D (6 levels, 8³ to 128³, in 3D), 2 features per level, bilinear/trilinear interpolation. The MLP has 2 layers of 64 units.
- Why not Fourier features: at 16 views, the Fourier-feature MLP converges to high-contrast null-space solutions (4.8 dB PSNR). The grid encoding is stable, 4 dB better at full views, and 7× faster.

### 3.3 Loss

$$\mathcal{L} = \mathcal{L}_{\text{Poisson}} + \lambda_{TV}\,\mathcal{L}_{TV} + \lambda_{mat}(t)\,\mathcal{L}_{mat} + \lambda_{sup}\,\mathcal{L}_{sup}$$

- **Poisson deviance:** with t = e^{-p_meas},
  $$\mathcal{L}_{\text{Poisson}} = 2\,\mathbb{E}\big[e^{-\hat p} + t\,\hat p - t + t\ln t\big].$$
  Rays that transmit more photons carry more weight, matching photon statistics.
- **TV:** anisotropic forward differences at random points inside the specimen, with a one-pixel step.
- **Material phases:**
  $$\mathcal{L}_{mat} = \mathbb{E}\,\min_k w_k(\mu - \mu_k)^2, \qquad \mu_k \in \{0\ \text{(air)},\ 1\ \text{(matrix)},\ 1.5\ \text{(inclusion)}\}.$$
  Optional weights w_k move the air/matrix decision boundary b, to tolerate partial-volume dips of thin cracks. On val this did not help (b = 0.6, 0.7, 0.8 gave 0.735, 0.751, 0.760 vs 0.771 at the default b = 0.5), so it is off. The weight ramps in linearly between 30% and 60% of training.
- **Support:** μ² at random points outside the specimen.

### 3.4 Optimization

- Adam, learning rate 1e-2 with cosine decay to 1e-4, 2,000 iterations (3,000 in 3D).
- 2,048 random rays × 256 samples per step, bfloat16 autocast for the MLP.
- Timing: about 30–45 s per 2D specimen and about 3 min per 3D specimen on an RTX 4060 Laptop GPU.

### 3.5 PhysiStruct-Hybrid

- A supervised U-Net (Section 4) maps the FBP image to an estimate μ_U.
- The neural field is first fitted to μ_U for 500 steps (warm start). Then the full PhysiStruct loss is optimized with an extra anchor term λ_a E(μ − μ_U)².
- λ_a = 0.1, tuned on val at 16 views. With λ_a = 0, the physics fit forgets the warm start (0.780); 10⁻³ gives 0.850, 10⁻² gives 0.930 and 10⁻¹ gives 0.937.
- The physics terms keep the result consistent with the measured projections. The anchor keeps the detail of the learned prior.

### 3.6 Measurement consistency as a trust check

$$\chi^2 = \mathbb{E}_{\text{rays}}\big[(A\mu - p_{\text{meas}})^2\, I_0 e^{-p_{\text{meas}}}\big],$$

where A re-projects the reconstruction (masked to the known specimen support) along every measured ray.
- Since Var(p_meas) ≈ 1/(I₀ e^{−p}), χ² ≈ 1 means the image explains the scan to the noise level, χ² < 1 that it also fits the noise, and χ² ≫ 1 that it contradicts the measurements.
- χ² uses only the scan itself, so it can be computed on real data without ground truth.

## 4. Experimental setup

- **Phantoms (2D):** a disk of matrix (μ = 1, ±3% smooth texture), 0–3 inclusions (μ = 1.5), 0–4 pores (μ = 0), and 1–3 random-walk cracks (length 0.2–0.7, width 1/2/3 px, 30% branched). Generated at 1024², evaluated at 256².
- **Phantoms (3D):** a cylinder with 1–3 penny-shaped cracks (random orientation, curvature, roughness, 1–2 voxels thick). Generated at 256³, evaluated at 128³.
- **CT simulation:** 4 sub-rays per detector bin (2×2 in 3D), 2,048 samples per ray. Views 8/16/32/64; photons per bin I₀ ∈ {10³, 10⁴, 10⁵, ∞}.
- **Splits:** 2D val = 5 specimens (tuning only), test = 20. 3D val = 2, test = 15.
- **Baselines:** FBP (window tuned), SART (passes and relaxation tuned), SART+TV (plus TV weight), plain INR (same network, MSE only). Every method's crack threshold is tuned on val, per view count.
- **Supervised baselines:** an FBPConvNet-style residual U-Net (7.8 M parameters). Input: the tuned FBP. Outputs: μ (as a residual on FBP) and a crack logit. Loss: L1 + BCE + soft Dice. Trained on 2,000 specimens from the same generator (disjoint seeds), for 60 epochs, with rotations, flips and fresh noise every step.
  - U-Net-16 is trained at 16 views and I₀ = 10⁴.
  - U-Net-mixed is trained over 8/16/32 views and I₀ = 10³/10⁴/10⁵.
  - Crack-probability thresholds are tuned on val per view count.
- **Distribution shift (E8):** three new sets of 10 specimens each, evaluated with every setting frozen (no re-tuning, no re-training).
  - *Crack networks:* 4–7 long, winding, often branched cracks.
  - *New material:* matrix μ = 0.6, inclusions 1.0, 8% matrix texture. PhysiStruct and the hybrid are told the new phases, as an operator would be.
  - *Square specimen:* instead of a disk.
- **Metrics:**
  - PSNR and SSIM inside the specimen.
  - Crack Dice/IoU, strict and with 1-px tolerance, with pores excluded.
  - Chamfer distance between crack skeletons.
  - Per-crack detection rate by width (a crack is detected if ≥ 50% of its length is found).
- **Statistics:** mean ± std over test specimens; paired Wilcoxon signed-rank test against PhysiStruct.

## 5. Results

### 5.0 Tuned hyperparameters (val only)

- **2D:** TV 1e-5, material 1e-2, support 1, Poisson data term, crack threshold 0.9 (val Dice 0.771 vs 0.671 for the plain INR and 0.692 for the best baseline).
- **3D:** TV 1e-5, no material prior (it produced isolated false-positive voxels in 3D), threshold 0.85 at 8 views.
- Full grids: `results/tune/phys16.csv` and `results/tune3d/phys3d_v8.csv`.

### 5.1 Accuracy vs number of views (E1; `results/tables/E1_views.md`, `fig_views.png`)

Crack Dice with 1-px tolerance, test, n = 20, I₀ = 10⁴:

| Views | FBP | SART | SART+TV | Plain INR | PhysiStruct | p vs best baseline |
|---|---|---|---|---|---|---|
| 8 | 0.419 | 0.636 | 0.658 | 0.584 | **0.694** | 0.12 |
| 16 | 0.765 | 0.785 | 0.673 | 0.689 | **0.864** | < 10⁻⁵ |
| 32 | 0.918 | 0.867 | 0.872 | 0.886 | **0.937** | 0.001 |
| 64 | 0.978 | 0.968 | 0.975 | **0.979** | 0.958 | n.s. |

- Among training-free methods, PhysiStruct has the best PSNR and SSIM at every view count (SSIM 0.82 / 0.85 / 0.91 / 0.95). The supervised U-Nets are compared in Section 5.8.
- The gain in crack detection is largest at 16 views.
- At 8 views it is best on every metric, but the margin over SART+TV is not significant.
- At 64 views, detection is a statistical tie: with dense data the priors slightly reduce recall of the thinnest cracks.

### 5.2 Robustness to noise (E2; `fig_noise.png`)

At 16 views, crack Dice for I₀ = 10³ / 10⁴ / 10⁵ / ∞:

| Method | 10³ | 10⁴ | 10⁵ | ∞ |
|---|---|---|---|---|
| FBP | 0.085 | 0.765 | 0.842 | 0.845 |
| SART | 0.207 | 0.785 | 0.835 | 0.838 |
| **PhysiStruct** | 0.400 | 0.864 | 0.926 | **0.972** |
| U-Net-16 | 0.099 | **0.973** | **0.988** | 0.987 |
| U-Net-mixed | **0.585** | 0.955 | 0.954 | 0.950 |
| Hybrid | 0.515 | 0.949 | 0.947 | 0.951 |

- Among training-free methods, PhysiStruct leads at every dose. The relative gain is largest at the highest noise, where the Poisson likelihood and the priors matter most.
- U-Net-16 collapses at I₀ = 10³ (0.099), a dose it never saw. Training over several doses (U-Net-mixed) fixes this.
- Without noise, PhysiStruct (0.972) beats U-Net-mixed and the hybrid: the physics fit uses clean data fully.

### 5.3 Ablation (E3; `fig_ablation.png`)

Crack Dice at 16 views, I₀ = 10⁴, n = 20:

| Variant | Dice |
|---|---|
| Full model | 0.864 |
| No support prior | 0.867 |
| No TV | 0.854 |
| No material prior | 0.852 |
| MSE + all priors | 0.752 |
| Poisson, no priors | 0.761 |
| Plain INR (MSE, no priors) | 0.689 |

- **Single priors are individually redundant.** Removing one is not significant, because the others compensate. They all favor bounded, piecewise-constant solutions, although TV and the material prior each raise SSIM markedly.
- **The data term and the priors are complementary.** Poisson alone adds +0.07 over MSE. The priors add +0.06 (with MSE) or +0.10 (with Poisson). All differences are p < 10⁻⁵.

### 5.4 Detection limit by crack width (E5; `fig_detection.png`)

- 2- and 3-px cracks are found 93–100% of the time by all methods at 8 and 16 views.
- 1-px cracks are rarely found at 8 views by any method. At 16 views, PhysiStruct finds 40% of them and SART+TV 70%.
- At 16 noisy views, a 1-px crack is close to the information limit of the data (see `results/figs/val_1000_thin_crack.png`: all methods show at most a faint trace).

### 5.5 Qualitative results (`fig_gallery.png`)

- PhysiStruct yields crisp crack lines and a clean matrix, while the baselines show blurred crack traces and streaks. Thin cracks are, however, fragmented into dashes.
- **Demo example (aligned crack):** a hand-drawn "∧" crack whose legs lie along two of the 16 beam directions. FBP and SART+TV smear both legs into an "X" across the specimen (Dice 0.67 / 0.69), because the crack's extent along the beam is not determined by the data. PhysiStruct recovers the "∧" (Dice 0.87).

### 5.6 3D results (E7; `results/tables/E7_3d.md`, `fig_3d_surfaces.png`, `fig_3d_slices.png`)

Test, n = 15, 128³:

| Metric | FBP | SART | SART+TV | Plain INR | PhysiStruct |
|---|---|---|---|---|---|
| Dice (tol.), 8 views | 0.723 | 0.751 | 0.793 | 0.803 | **0.883** |
| Strict Dice, 8 views | 0.568 | 0.529 | 0.571 | 0.590 | **0.681** |
| Dice (tol.), 16 views | 0.965 | 0.953 | 0.940 | 0.972 | **0.985** |
| PSNR (dB), 8 views | 20.2 | 26.9 | **29.5** | 26.5 | 26.1 |

- PhysiStruct beats every baseline at both view counts (paired Wilcoxon, p < 10⁻³).
- Reconstructed crack surfaces lie a median of about 1 voxel from the truth, against 2.1 voxels for SART+TV on the example specimen.
- SART+TV has the higher PSNR/SSIM in 3D.

### 5.7 Encoding and seed stability (E4, E6; `results/tables/E4_encoding.md`, `E6_seeds.md`)

With identical physics losses at 16 views (5 test specimens), crack Dice by encoding:

| Encoding | Dice |
|---|---|
| **Multi-resolution grid** | **0.888** |
| Fourier σ = 10 | 0.860 |
| Fourier σ = 5 | 0.816 |
| SIREN | 0.751 |

- The priors stabilize the Fourier MLP, which collapses without them, but the grid encoding remains the most accurate and is 2–4× faster.
- Across three optimization seeds, mean Dice varies by 0.02 (0.888 / 0.848 / 0.865), an order of magnitude below the gain over the best baseline.

### 5.8 Supervised U-Nets and the hybrid (`results/tables/E1_views.md`, `E2_noise.md`)

Crack Dice (tol.), test, n = 20, I₀ = 10⁴ unless stated:

| Setting | PhysiStruct | U-Net-16 | U-Net-mixed | Hybrid |
|---|---|---|---|---|
| 8 views | 0.694 | 0.730 | 0.835 | **0.838** |
| 16 views | 0.864 | **0.973** | 0.955 | 0.949 |
| 32 views | 0.937 | **0.990** | 0.949 | 0.947 |
| 64 views | 0.958 | **0.995** | 0.966 | 0.964 |
| 16 views, I₀ = 10³ | 0.400 | 0.099 | **0.585** | 0.515 |

- **In distribution, supervision wins clearly.** With 2,000 labelled specimens from the same generator, U-Net-16 reaches 0.973 at its training setting.
- **It is brittle outside its training acquisition:** 0.730 at 8 views and 0.099 at I₀ = 10³. Mixed training removes most of this, at a small cost at the best setting.
- **The hybrid** has the best Dice, PSNR (27.6 dB) and Chamfer distance at 8 views. Elsewhere it matches its U-Net prior on Dice and improves image quality (16 views: SSIM 0.86 vs 0.70, PSNR 29.8 vs 28.5 dB).

### 5.9 Distribution shift (E8; `results/tables/E8_ood.md`, `E8_ood_oracle.md`, `E8_ood_contrast.md`)

Crack Dice (tol.), n = 10 per set, I₀ = 10⁴, nothing re-tuned:

| Set | Views | Best classical | U-Net-16 | U-Net-mixed | PhysiStruct | Hybrid |
|---|---|---|---|---|---|---|
| Crack networks | 16 | 0.747 | **0.904** | 0.890 | 0.837 | 0.891 |
| Crack networks | 8 | 0.595 | 0.602 | 0.679 | 0.648 | **0.688** |
| New material | 16 | **0.571** | 0.027 | 0.040 | 0.181 | 0.468 |
| New material | 8 | 0.344 | 0.035 | 0.039 | 0.156 | **0.371** |
| Square specimen | 16 | 0.777 | **0.941** | 0.917 | 0.913 | 0.917 |
| Square specimen | 8 | 0.599 | 0.514 | 0.584 | **0.752** | 0.661 |

- **New crack patterns and shapes:** the U-Nets transfer well at 16 views. At 8 views on the square specimen, PhysiStruct is best of all (0.752 vs at most 0.661).
- **New material: the U-Nets collapse.** Their image is wrong (PSNR ≈ 10 dB), not just their threshold: even the best possible probability threshold gives only 0.03 / 0.26. The hybrid is the most robust learned method (0.468), because the physics fit corrects the U-Net.
- **New material, PhysiStruct:** it has the most accurate image (PSNR 25.9 dB) and reproduces the matrix texture faithfully (std 0.076 vs 0.072 true), yet its crack Dice is low.
  - Even an oracle threshold chosen on the test set only reaches 0.389.
  - Threshold-free, crack and matrix pixels are separated as well as by SART (AUC 0.941 vs 0.941; SART+TV 0.950). But the thin-crack contrast is the lowest (0.25 vs 0.32): TV and the phase prior flatten 1–2 px cracks, which then drown in the 8% texture.
  - A single global intensity threshold is therefore the wrong crack detector for textured materials (Section 6).
- Without the new phases (default 1.0/1.5 on a 0.6 material), PhysiStruct fails completely (0.044). The material prior must match the material.

### 5.10 Measurement consistency (`results/tables/consistency.md`)

χ² per ray (Section 3.6), mean [min–max] over specimens:

| Method | Test, 16 views | Test, 8 views | Networks | New material | Square |
|---|---|---|---|---|---|
| True phantom | 1.12 [1.07–1.16] | 1.12 [1.07–1.19] | 1.13 | 1.06 | 1.82 |
| SART | 0.35 | 0.21 | 0.36 | 0.31 | 2.12 |
| U-Net-16 | 1.09 [1.02–1.13] | 1.75 [1.28–3.93] | 1.24 | **205** [192–222] | 12.1 |
| U-Net-mixed | 0.83 [0.72–0.93] | 0.90 [0.73–1.17] | 1.20 | **516** [491–533] | 3.22 |
| PhysiStruct | 0.85 [0.82–0.90] | 0.80 [0.73–0.87] | 0.92 | 0.69 | 1.68 |
| Hybrid | 0.93 [0.87–0.99] | 0.84 [0.76–0.95] | 1.10 | 15.5 | 2.94 |

- In distribution, every learned method explains the scan (χ² ≈ 1). SART's χ² < 1 shows that it also fits the noise, the source of its streaks.
- On the new material, the U-Net images contradict the scan by two orders of magnitude. **Every U-Net failure is flagged without ground truth**, with a wide margin: in distribution its maximum is 3.9, on the new material its minimum is 192.
- PhysiStruct stays consistent by construction. The hybrid's 15.5 is the price of its anchor toward a wrong prior.
- Methodological note: without masking to the specimen, the U-Nets show χ² ≈ 200 even in distribution. This comes entirely from leftover streaks outside the object, which no metric scores, so the masked version is reported.

### 5.11 Texture-aware crack detection (E9; `results/tables/E9_texture.md`)

The global detector (μ < t·μ_matrix) mistakes the dark parts of a textured matrix for cracks. The texture-aware detector compares each pixel with its local matrix level:

```latex
\text{crack}(x) \iff \mu(x) < t \cdot \bar\mu_{\text{local}}(x), \qquad \bar\mu_{\text{local}} = \frac{G_\sigma * (\mu\, w)}{G_\sigma * w}
```

- w marks matrix-like pixels, |μ − μ_m| < 0.35 μ_m, minus the suspected crack pixels of a first pass. σ = 6 px was fixed in advance: wider than the cracks, narrower than the texture.
- Its threshold was tuned per method and view count on the validation specimens, as for every method. Only detection changes; the reconstructions are the same.
- Disclosure: the idea came from the E8 results, and a first version was explored on E8 data before this protocol was fixed. The textured-material numbers are therefore not a fully blind test.

Crack Dice (1-px tolerance), global → texture-aware:

| Setting | SART+TV | Plain INR | PhysiStruct | Hybrid |
|---|---|---|---|---|
| Textured material, 16 views (n = 10) | 0.268 → **0.666** | 0.270 → **0.593** | 0.181 → **0.426** | 0.468 → 0.252 |
| Standard test, 16 views (n = 20) | 0.673 → 0.793 | 0.689 → 0.789 | 0.864 → 0.846 | 0.949 → 0.949 |
| Standard test, 8 views (n = 20) | 0.658 → 0.539 | 0.584 → 0.373 | 0.694 → 0.572 | 0.838 → 0.834 |

- On the textured material the gains are large and significant for SART+TV and Plain INR (p = 0.002). For PhysiStruct the gain is large but not significant with 10 specimens (p = 0.064).
- It is a trade-off. At 8 views, streak artefacts make the local level unreliable. On homogeneous material, PhysiStruct is slightly better with the global threshold. The hybrid gets worse on the textured material.
- It is therefore offered as an operating mode for materials known to be textured, the same kind of prior knowledge as the material phases.

### 5.12 Automatic crack report (E10; `results/tables/E10_crack_report.md`)

For an inspector, a crack map is not yet an answer. The crack report (`physistruct/report.py`) measures every detected crack:

- Fragments closer than 2 px are merged.
- Length is measured on the skeleton: 1 per straight step, √2 per diagonal.
- Mean width = area ÷ length.
- Orientation = the principal axis of the skeleton.
- Position is the centroid.
- Values are in millimetres for an assumed 20 mm field of view.

The report from each method's crack map was compared with the report from the true crack map on the 20 test specimens (40 cracks, 219 mm in total):

| 16 views | Right crack count | Median error of total length |
|---|---|---|
| PhysiStruct-Hybrid | **90%** | 6% |
| U-Net-mixed | 80% | 4% |
| PhysiStruct | 75% | 14% |
| FBP | 40% | 33% |
| SART+TV | 20% | 25% |

At 8 views the right count drops to 65% (hybrid, U-Net) and 40% (PhysiStruct). Thin cracks found as dashes are the main source of count errors.

## 6. Discussion

- **Why physics helps:** the priors restrict the null space of sparse-view CT to physically plausible specimens.
- **Physics vs supervision:** with abundant matching labelled data, a supervised U-Net is more accurate. When the acquisition or the material changes, it can fail badly and silently. PhysiStruct needs no labels and stays consistent with every scan. The hybrid gets most of both. The χ² check tells an operator which regime they are in, without ground truth.
- **Limitation, textured materials:** a single global threshold confuses texture with thin cracks. The texture-aware detector (Section 5.11) fixes much of this, but at a cost on homogeneous material and at 8 views, so it remains an operator-selected mode. Choosing it automatically would need textured validation data. A small learned segmenter on top of the physics reconstruction is the next step.
- **Limitation, sub-pixel cracks:** 1-px cracks are near the information limit at 8–16 noisy views. PhysiStruct's priors fragment or erase some of them, and SART+TV finds more of them at 16 views. A partial-volume-aware phase prior did not help.
- **Limitation, the hybrid's anchor:** a fixed anchor weight trusts the U-Net even when it is wrong (χ² = 15.5 on the new material). Relaxing the anchor when χ² is high is simple future work.
- **Limitation, dense data:** at 64 views the priors cost a little recall (tie on detection), although image quality stays far better.
- **Limitation, 3D fidelity:** in 3D, SART+TV gives higher PSNR/SSIM. Our priors target crack recovery.
- **Limitation, synthetic data:** parallel-beam geometry and a known phase set. Real scanners use cone beams, and have beam hardening and scatter.
- **Limitation, per-specimen fitting time:** about 40 s in 2D and minutes in 3D. Meta-learned initialization could reduce it.
- Future work: real micro-CT data, cone-beam geometry, texture-aware crack detection, an adaptive hybrid anchor, crack-surface (SDF) representations.

## 7. Conclusion

Physics-informed neural fields make hidden cracks visible from a handful of X-rays without any training data. With a Beer–Lambert/Poisson measurement model and simple material priors, PhysiStruct is the most accurate training-free method in the sparse-view regime (16 views in 2D, 8 views in 3D), with the best 2D image quality. Supervised networks are more accurate when their training data matches the test data, but can fail silently when it does not. Combining a learned prior with the physics fit gives the most robust learned method, and measurement consistency gives a label-free check of when a result can be trusted. The remaining gaps are sub-pixel cracks at extreme sparsity, textured materials and realistic scanner physics, which are the natural next steps.

## References

- Andersen, A. H., & Kak, A. C. (1984). Simultaneous algebraic reconstruction technique (SART). *Ultrasonic Imaging*.
- Batenburg, K. J., & Sijbers, J. (2011). DART: a practical reconstruction algorithm for discrete tomography. *IEEE Transactions on Image Processing*.
- Cai, Y., et al. (2024). Structure-aware sparse-view X-ray 3D reconstruction (SAX-NeRF). *CVPR*.
- Jin, K. H., McCann, M. T., Froustey, E., & Unser, M. (2017). Deep convolutional neural network for inverse problems in imaging. *IEEE Transactions on Image Processing*.
- Kak, A. C., & Slaney, M. (1988). *Principles of Computerized Tomographic Imaging*. IEEE Press.
- Mildenhall, B., et al. (2020). NeRF: Representing scenes as neural radiance fields for view synthesis. *ECCV*.
- Müller, T., Evans, A., Schied, C., & Keller, A. (2022). Instant neural graphics primitives with a multiresolution hash encoding. *ACM Transactions on Graphics (SIGGRAPH)*.
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics*.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.
- Rudin, L. I., Osher, S., & Fatemi, E. (1992). Nonlinear total variation based noise removal algorithms. *Physica D*.
- Shen, L., Pauly, J., & Xing, L. (2022). NeRP: Implicit neural representation learning with prior embedding for sparsely sampled image reconstruction. *IEEE Transactions on Neural Networks and Learning Systems*.
- Sidky, E. Y., & Pan, X. (2008). Image reconstruction in circular cone-beam computed tomography by constrained, total-variation minimization. *Physics in Medicine and Biology*.
- Sitzmann, V., et al. (2020). Implicit neural representations with periodic activation functions. *NeurIPS*.
- Tancik, M., et al. (2020). Fourier features let networks learn high frequency functions in low dimensional domains. *NeurIPS*.
- Zha, R., Zhang, Y., & Li, H. (2022). NAF: Neural attenuation fields for sparse-view CBCT reconstruction. *MICCAI*.

*(Check every reference against the original paper before submission.)*
