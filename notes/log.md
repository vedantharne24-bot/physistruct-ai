# PhysiStruct AI: project log

Findings and decisions, in order. This log is the raw material for the report's
method, experiments and discussion sections.

## Phase 0–3: setup, data, baselines

- **Environment:** Python 3.12, PyTorch 2.14 + CUDA 12.6, RTX 4060 Laptop (8 GB).
- **Simulator checks** (`tests/`) all pass: analytic disk and sphere chord lengths, angle and row conventions, mirror symmetry, linearity, and the Poisson noise model.
- **Gate 3:** FBP at 180 noiseless views reaches 37.9 dB PSNR, so simulation and reconstruction geometry agree.
- **Untuned baselines were misleadingly weak.** At 16 views, the default FBP filter and a fixed 0.5 crack threshold gave Dice (tol.) 0.38. After tuning the filter/passes/TV weight **and** the crack threshold per method on val, it rose to about 0.70.
  - Semi-convergence: SART accuracy *drops* with more passes on noisy data, so the number of passes has to be tuned.
  - Report the tuned baselines only, and mention the tuning protocol.
- The zoom box initially centered between cracks. It now uses the densest crack window.

## Phase 4: INR model

- **Fourier-feature MLP** (σ = 10, 256 frequencies, 4×256):
  - 180 views: 31.7 dB in 300 s.
  - **16 noisy views: collapses to 4.8 dB.** It produces high-contrast blobs that fit the 16 projections but are unrelated to the object: a null-space solution of the under-determined problem. This is good material for the report (why priors matter).
- **Multi-resolution dense grid encoding** (Instant-NGP style, 8 levels 16→512, tiny 2×64 MLP):
  - 180 views: **35.9 dB in 47 s** (7× faster, 4 dB better). Gate 4 passed.
  - 16 noisy views: 23.0 dB, stable, visually similar to SART.
  - **Decision:** the grid encoding is the main model. The Fourier encoding stays for the encoding ablation.
- Training converges by about 2,000 iterations, so the standard is 2,000 (about 30–45 s per 2D reconstruction).

## Phase 5: physics priors (tuning on val, 16 views, I₀ = 10⁴)

- Plain INR with its tuned threshold (0.85): val Dice (tol.) **0.671**. This is the fair "no physics" reference, on par with SART (0.692).
- First look (specimen 1001): TV 1e-5 + material 1e-2 gives Dice 0.92 vs 0.20 for the plain INR at a fixed threshold. The matrix is clean, and pores and inclusions are crisp.
- TV ≥ 1e-4 erases thin cracks (Dice 0). TV has to stay around 1e-6 to 1e-5.
- Material prior alone: 3e-3 → 0.689, 1e-2 → 0.691, 3e-2 → 0.501 (too strong: unstable).
- Best so far: TV 3e-6 + material 1e-2 → **0.757**. Per specimen:
  - 3 of 5 are excellent (0.93–0.97).
  - Specimens 1000 and 1004 fail (recall 0.19 / 0.57). They contain the **1-px-wide cracks**.
- **Failure mode (thin cracks):** the material prior assumes pure phases. A 1-px crack is a partial-volume dip (μ ≈ 0.6–0.8), and the prior snaps it back to matrix.
  - Fix under test: a shifted phase boundary (`loss.phase_boundary`), i.e. weighted phase distances so that μ < b is pulled toward air.
  - Physically, cracks are the thin, rare phase, so partial-volume voxels should not be forced into the matrix.
- The crack threshold hit the edge of the search range (0.90), so the range was widened to 0.95 for all methods.
  After re-scoring, every method keeps its choice (PhysiStruct 0.90, plain INR 0.85, baselines unchanged), so these are genuine optima.

### Final tuning result (val, 16 views, I₀ = 10⁴, 5 specimens; `results/tune/phys16.csv`)

| TV \ material | 0 | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|
| 0 | 0.616 | 0.689 | 0.691 | 0.501 |
| 3e-6 | 0.709 | 0.681 | 0.757 | 0.691 |
| **1e-5** | 0.748 | 0.728 | **0.771** | 0.623 |
| 3e-5 | 0.686 | 0.669 | 0.638 | 0.551 |

- **Frozen:** TV 1e-5, material 1e-2, crack threshold 0.90. For reference: plain INR 0.671, SART 0.692, FBP 0.707, SART+TV 0.686.
- Reading the table:
  - TV is the most important prior: every TV = 0 config is weaker.
  - The material prior helps at 1e-2 on top of TV. At 3e-2 it becomes unstable (high std: some specimens lose cracks).
  - TV ≥ 3e-5 starts erasing thin cracks.
- **Phase boundary (negative result):** b = 0.6 → 0.735, b = 0.7 → 0.751, both below the default boundary (0.771). Thin-crack recall on specimen 1000 was unchanged.
  - The 1-px crack in specimen 1000 is barely visible to *any* method at 16 noisy views (SART shows only a faint trace; `results/figs/val_1000_thin_crack.png`). It is an information limit of the data, not an artifact of the prior. E5 quantifies this.
  - `phase_boundary` stays in the code but is off by default.

## Threshold protocol (applies to every method)

- Crack thresholds are tuned on val **per view count** for all methods, baselines and INRs alike (at I₀ = 10⁴). Other doses use the threshold for that view count.
- The INR per-view thresholds were added after E1 had run with the 16-view threshold. The saved test reconstructions were re-scored (`scripts/rescore.py`) without refitting.
  - Only the plain INR changed: 0.80 at 32 views and 0.75 at 64. PhysiStruct uses 0.9 at every view count.
- Val at 64 views: plain INR 0.954, SART+TV 0.972, PhysiStruct 0.923. With dense data, the priors add a little bias.

## Phase 6, E1: accuracy vs views (test, n = 20, I₀ = 10⁴)

| Views | FBP | SART | SART+TV | Plain INR | **PhysiStruct** | p vs best baseline |
|---|---|---|---|---|---|---|
| 8 | 0.419 | 0.636 | 0.658 | 0.584 | **0.694** | 0.12 (n.s.) |
| 16 | 0.765 | 0.785 | 0.673 | 0.689 | **0.864** | < 1e-5 |
| 32 | 0.918 | 0.867 | 0.872 | 0.886 | **0.937** | 0.0014 |
| 64 | 0.978 | 0.968 | 0.975 | 0.979 | 0.958 | n.s. |

Values are Dice with 1-px tolerance.

- **Image quality:** PhysiStruct has the best PSNR and SSIM at every view count, e.g. SSIM 0.82 / 0.85 / 0.91 / 0.95 against at most 0.69 for any baseline.
- **Strict Dice:** best at 8 and 16 views. FBP is slightly higher at 32 and 64.
- **Detection limit (E5 data):** 1-px cracks are rarely found at 8 views by anyone. At 16 views, SART+TV finds 70% of them and PhysiStruct 40%. 2-px and 3-px cracks: 93–100% for all methods.
- **Honest summary:** the biggest gain is at 16 views. At 8 views the gain over SART+TV is not significant. At 64 views it is a tie on detection, but with far better image quality.
- **Qualitative** (`fig_gallery.png`): PhysiStruct gives crisp crack lines while the baselines give blurry smudges, but thin cracks come out fragmented into dashes.

## Phase 6, E3: ablation (test, n = 20, 16 views, I₀ = 10⁴)

| Variant | Dice (tol.) | SSIM | p vs full |
|---|---|---|---|
| Full PhysiStruct | 0.864 | 0.853 | – |
| No support prior | 0.867 | 0.892 | 0.87 |
| No TV | 0.854 | 0.732 | 0.37 |
| No material prior | 0.852 | 0.765 | 0.47 |
| MSE instead of Poisson | 0.752 | 0.686 | < 1e-4 |
| Plain INR (MSE, no priors) | 0.689 | 0.493 | < 1e-4 |

- **Physics as a whole:** +0.175 Dice over the plain INR (p < 1e-4).
- **The three priors overlap in function** (bounded, piecewise-constant solutions). Removing any single one is not significant on test, although TV and material each improve SSIM a lot.
- **Poisson vs MSE: caveat.** MSE is 2–5× larger than the Poisson deviance for the same residual (the deviance ≈ e^{-p}·Δp²). Switching the data term therefore also weakens the priors relative to the data, and the drop mixes the noise model with prior re-weighting. The added variant `abl_poisson_only` (Poisson data term, no priors) separates the two.
- **Result of `abl_poisson_only`** (test, n = 20):

  | Variant | Dice (tol.) |
  |---|---|
  | Plain INR (MSE, no priors) | 0.689 |
  | MSE + priors | 0.752 |
  | Poisson, no priors | 0.761 |
  | **Poisson + priors (full)** | **0.864** |

  All pairs differ with p < 1e-5. The Poisson noise model adds about +0.07 over MSE. The priors add +0.06 with MSE and +0.10 with Poisson. **The two are complementary**, and the full model needs both. This is the clean ablation story.
- **Val (n = 5) disagreed with test** on single components (val: no-support 0.675, MSE 0.777). With 5 specimens and per-specimen std ≈ 0.2, val rankings of small differences are unreliable. Final claims use test n = 20 plus Wilcoxon tests.

## Phase 6, E4 and E6 (test, 5 specimens, 16 views, I₀ = 10⁴)

- **E4, encodings with the same physics losses:**

  | Encoding | Dice (tol.) | PSNR |
  |---|---|---|
  | **Grid (ours)** | **0.888** | 26.8 |
  | Fourier σ = 10 | 0.860 | 23.2 |
  | Fourier σ = 5 | 0.816 | 24.0 |
  | SIREN | 0.751 | 23.8 |

  - With the physics priors the Fourier MLP no longer collapses (compare 4.8 dB without priors), but it stays below the grid encoding and is 2–4× slower.
  - Val agreed: grid 0.771, Fourier σ = 5 0.716, σ = 10 0.698, SIREN 0.558.
- **E6, seed stability:** three optimization seeds give means of 0.888, 0.848 and 0.865 (std 0.02). The mean per-specimen spread is 0.024, well below the 16-view gain over the best baseline (+0.08).
- Timing columns in the CSV are inflated wherever jobs ran concurrently. Solo timing is about 45 s (grid) vs 170–270 s (Fourier/SIREN) per 2D fit.

## Supervised baseline: U-Net (FBPConvNet-style)

- **Setup:**
  - 2,000 training specimens from the same generator (seeds 10000–11999, disjoint from val and test).
  - Input: FBP of a fresh noisy measurement each step. Augmentation: rotations and flips.
  - Output: μ (residual on FBP) and a crack logit. Loss: L1 + BCE + soft Dice. 7.8 M parameters, 60 epochs, about 30 min each.
- **Two variants:**
  - `unet16`: trained only at 16 views, I₀ = 10⁴.
  - `unet_mixed`: trained on 8/16/32 views and doses 10³/10⁴/10⁵.
- Crack-probability thresholds were tuned on val per view count, like every other method.
- **Test results (n = 20), Dice with 1-px tolerance:**

  | Setting | PhysiStruct | U-Net-16 | U-Net-mixed |
  |---|---|---|---|
  | 8 views | 0.694 | 0.730 | **0.835** |
  | 16 views | 0.864 | **0.973** | 0.955 |
  | 32 views | 0.937 | **0.990** | 0.949 |
  | 64 views | 0.958 | **0.995** | 0.966 |
  | 16 views, I₀ = 10³ | 0.398 | **0.099 (collapse: unseen noise)** | 0.585 |

- **Honest conclusion:**
  - With abundant labelled data from the *same* distribution, supervised learning is clearly more accurate.
  - It fails when the acquisition differs from training: U-Net-16 under heavy noise.
  - PhysiStruct's value is no labelled data plus measurement consistency.
  - E8 (distribution shift) quantifies generalization over specimen types.
- **Live demo:** on a hand-drawn crack (16 views), the U-Net scored 0.96, PhysiStruct 0.74 and SART+TV 0.62. Simple drawn strokes resemble the training cracks.

## Hybrid: PhysiStruct-Hybrid (learned prior + physics)

- **Method:**
  1. Warm-start the neural field on the U-Net-mixed estimate (500 steps).
  2. Run the full PhysiStruct physics fit with an extra anchor term λₐ·E(μ − μ_UNet)².
- **Val tuning (16 views):** λₐ = 0 → 0.780 (the physics fit "forgets" the warm start), 1e-3 → 0.850, 1e-2 → 0.930, **1e-1 → 0.937** (chosen, threshold 0.85).
- **Test:** 8 views 0.838 (best of all methods), 16 views 0.949, 32 views 0.947. About the same as its U-Net prior, but every result is consistent with the measured projections.

- **Noise (16 views, I₀ = 10³ / 10⁴ / 10⁵ / ∞):** hybrid 0.515 / 0.949 / 0.947 / 0.951, against U-Net-mixed 0.585 / 0.955 / 0.954 / 0.950 and PhysiStruct 0.400 / 0.864 / 0.926 / 0.972. The hybrid improves image quality over its U-Net prior (16 views: SSIM 0.86 vs 0.70, PSNR 29.8 vs 28.5 dB).

## E8: distribution shift (3 sets × 10 specimens, I₀ = 10⁴, nothing re-tuned)

- **Sets** (`configs/ood_2d.yaml`):
  - *networks:* 4–7 long, winding, often branched cracks.
  - *material:* μ_matrix 0.6, inclusions 1.0, 8% matrix texture. PhysiStruct and the hybrid get the known phases; `physistruct_blind` keeps the default phases.
  - *square:* square specimen instead of a disk.
- **Crack Dice (tol.), 16 views:**

  | Set | best classical | U-Net-16 | U-Net-mixed | PhysiStruct | Hybrid |
  |---|---|---|---|---|---|
  | networks | 0.747 (SART) | **0.904** | 0.890 | 0.837 | 0.891 |
  | material | **0.571** (FBP) | 0.027 | 0.040 | 0.181 | 0.468 |
  | square | 0.777 (SART) | **0.941** | 0.917 | 0.913 | 0.917 |

- **8 views:** networks: hybrid 0.688, U-Net-mixed 0.679, PhysiStruct 0.648, U-Net-16 0.602. Square: **PhysiStruct 0.752**, hybrid 0.661, SART+TV 0.599, U-Net-mixed 0.584. Material: hybrid 0.371, FBP 0.344, PhysiStruct 0.156, U-Nets ≈ 0.04.
- **The U-Nets collapse on the new material.** Their image is wrong (PSNR ≈ 10 dB), not just their threshold: even the best possible probability threshold gives 0.03 / 0.26.
- **PhysiStruct on the new material has the most accurate image** (PSNR 25.9 dB), with the texture reproduced faithfully (matrix std 0.076 vs 0.072 true). Yet crack Dice is low.
  - Oracle threshold (`scripts/ood_analysis.py`, chosen on the test set, an upper bound only): 0.181 → 0.389. So it is not only threshold calibration.
  - Threshold-free (`scripts/ood_contrast.py`): crack-vs-matrix AUC 0.941, as good as SART (0.941), and close to SART+TV (0.950). But PhysiStruct has the lowest thin-crack contrast (0.25 vs 0.32 for SART): TV and the phase prior flatten 1–2 px cracks, which then drown in the 8% texture.
  - **Conclusion:** a single global intensity threshold is the wrong crack detector for textured materials. A texture-aware detector is future work. Fixing this now on the test sets would be post-hoc, so it is reported as a limitation.
- The blind variant (default phases 1.0/1.5 on a 0.6 material) fails completely (0.044, PSNR 7 dB): the material prior must know the phases.
- Fixed thresholds were near-optimal for PhysiStruct, the hybrid and the U-Nets on networks and square (oracle gain ≤ 0.01). The classical methods gain 0.05–0.16 from an oracle threshold on the new sets.

## Measurement consistency: a built-in trust check (`scripts/consistency.py`)

- χ² per ray = mean (Aμ − p_meas)² · I₀ e^(−p_meas), computed on the reconstruction masked to the specimen. ≈ 1: the image explains the scan to the noise level. < 1: it also fits the noise. ≫ 1: it contradicts the scan. **It needs no ground truth.**
- **First attempt was misleading:** without the mask, the U-Nets scored χ² ≈ 200 even in distribution. All of that came from leftover FBP streaks *outside* the specimen (mean |μ| 0.30 there), which are never scored. With the mask, the U-Nets are consistent in distribution. The masked version is the one reported.
- **Test split:** PhysiStruct 0.80–0.96, hybrid 0.84–1.16, U-Nets 0.54–1.75 (max over specimens 3.9), true phantom 1.01–1.13. SART and SART+TV 0.2–0.6 (they fit noise). FBP up to 32 at 8 views.
- **E8 material set:** U-Net-16 **205** [192–222], U-Net-mixed **516** [491–533], hybrid 15.5, PhysiStruct 0.69, true phantom 1.06. Every U-Net failure is flagged, with a wide margin over the in-distribution maximum (3.9).
- The hybrid's 15.5 on the material set is the price of the anchor term: it is pulled toward the wrong U-Net image. The anchor weight could be relaxed automatically when χ² is high (future work).
- Square: even the true phantom has χ² 1.82 (straight edges discretize less well); U-Net-16 12.1, PhysiStruct 1.68.

## Phase 7: 3D results (test, 5 specimens, I₀ = 10⁴)

- At 16 views, 3D is saturated for all methods (the 128³ grid needs fewer views than 256² in 2D), so 8 views is the informative regime.
- 3D weights were tuned on 3D val at 8 views: TV 1e-5, **no material prior** (it caused salt-like speckle; 0.756 with it vs 0.769 without).

| Metric | FBP | SART | SART+TV | Plain INR | **PhysiStruct** |
|---|---|---|---|---|---|
| Dice (tol.), 8 views | 0.720 | 0.765 | 0.817 | 0.830 | **0.911** |
| Dice (tol.), 16 views | 0.975 | 0.962 | 0.946 | 0.976 | **0.988** |
| Strict Dice, 8 views | 0.582 | 0.548 | 0.598 | 0.625 | **0.715** |
| PSNR, 8 views | 20.3 | 27.1 | **29.9** | 26.6 | 26.2 |

- SART+TV has better overall PSNR/SSIM in 3D. PhysiStruct's priors optimize crack recovery, not voxel-wise fidelity.
- **Final 3D test (n = 15, `results/tables/E7_3d.md`):** 8 views: FBP 0.723, SART 0.751, SART+TV 0.793, plain INR 0.803, **PhysiStruct 0.883** (p < 10⁻³ vs every baseline). 16 views: 0.965 / 0.953 / 0.940 / 0.972 / **0.985**. The table above (n = 5) is superseded.
- **Run-to-run nondeterminism:** the same 3D config scored 0.769 in tuning and 0.736 when re-run, because of GPU atomic adds in the grid backward pass. E6 quantifies this in 2D.

## Phase 8: demo app

- `app.py` (Gradio 6). Draw-scan-reconstruct runs live: FBP and SART+TV in about 2 s, PhysiStruct streams its reconstruction every 100 iterations (about 45 s).
- Striking demo case: a hand-drawn "∧" crack whose two legs lie almost exactly along two of the 16 beam directions (±33.75°).
  - FBP and SART+TV smear both legs into an "X" of lines across the whole specimen (Dice 0.67 / 0.69). The crack's extent along the beam is undetermined by the data.
  - PhysiStruct recovers the "∧" (Dice 0.87): the priors resolve the ambiguity.

## Upgrade 1, E9: texture-aware crack detection (`scripts/texture_detector.py`)

- **Motivation:** on the E8 textured material, PhysiStruct had the most accurate image but a low crack Dice (0.181). A single global threshold, μ < t·μ_matrix, marks the dark parts of the texture as cracks.
- **Detector:** μ < t × *local* matrix level, using `metrics.local_background`.
  - The local level is a Gaussian-weighted mean of matrix-like pixels (|μ − μ_m| < 0.35 μ_m), computed twice; the second pass leaves out suspected crack pixels.
  - Scale σ = 6 px, fixed in advance from physics: wider than any crack (≤ 3 px), narrower than the texture (about 16 px). It was not tuned.
- **First attempts, on E8 data only to understand the behaviour (not used for any reported number):**
  - One pass, old thresholds: textured material improved a lot (PhysiStruct 0.18 → 0.45), but familiar specimens got worse (networks 0.837 → 0.797).
  - Two passes: still worse on familiar specimens. The diagnosis: precision 0.896 → 0.983, but recall 0.936 → 0.825. The old threshold no longer fits, so the detector needs its own tuning.
- **Protocol:** the detector's threshold is tuned per method and view count on the 5 val specimens. This needed new val reconstructions for the INR methods at 8 and 16 views (30 fits; `run_experiments.py` gained a `--views` filter). It is then applied once to test and E8, with the same reconstructions; only detection changes.
- **Tuned thresholds** (`results/tune/texture_thresholds.yaml`) are mostly the same as the global ones (PhysiStruct 0.9 at 8 and 16 views).
- **Results, crack Dice (`results/tables/E9_texture.md`):**

  | Setting | SART+TV | Plain INR | PhysiStruct | Hybrid |
  |---|---|---|---|---|
  | Textured material, 16 views | 0.268 → **0.666** (p = 0.002) | 0.270 → **0.593** (p = 0.002) | 0.181 → **0.426** (p = 0.064, n.s.) | 0.468 → 0.252 (worse) |
  | Textured material, 8 views | 0.253 → 0.479 | 0.258 → 0.362 | 0.156 → 0.334 (n.s.) | 0.371 → 0.181 (worse) |
  | Standard test, 16 views | 0.673 → 0.793 | 0.689 → 0.789 | 0.864 → 0.846 (n.s.) | 0.949 → 0.949 |
  | Standard test, 8 views | 0.658 → 0.539 | 0.584 → 0.373 | 0.694 → 0.572 (worse) | 0.838 → 0.834 |

- **Honest conclusion: it is a trade-off, not a universal improvement.**
  - It helps clearly on textured material.
  - On homogeneous material it helps the blurry classical methods at 16 views. It hurts at 8 views, where streaks make the local level unreliable, and costs PhysiStruct a little.
  - **Use:** an operating mode that the operator switches on for textured materials. This is the same kind of material knowledge already given to PhysiStruct as its phases. In the web app it is a switch, and the verdict suggests it for the textured material.
  - An automatic choice (estimating the texture from the image) would need textured validation data, which we do not have, so it was not added.

## Upgrade 2, E10: automatic crack report (`physistruct/report.py`, `scripts/crack_report_eval.py`)

- **What it measures, for every detected crack:**
  - Fragments closer than 2 px are joined into one crack.
  - Length is measured on the skeleton: 1 per straight step, √2 per diagonal.
  - Width = area ÷ length.
  - Angle = the principal axis of the skeleton.
  - Position is the centroid. All values are in mm, assuming a 20 mm field of view (0.078 mm/px, `configs/default_2d.yaml: report`).
- **Check:** the report computed from each method's crack map is compared with the report from the ground-truth crack map, on 20 test specimens (40 true cracks, 219 mm in total).

  | 16 views | right crack count | count error | total length error (median) |
  |---|---|---|---|
  | Hybrid | **90%** | 0.10 | 6% |
  | U-Net-mixed | 80% | 0.25 | 4% |
  | PhysiStruct | 75% | 0.25 | 14% |
  | FBP | 40% | 0.90 | 33% |
  | SART+TV | 20% | 2.10 | 25% |

  At 8 views: hybrid and U-Net 65%, PhysiStruct 40%, SART+TV 25%, FBP 5%.

## Web app: crack report, detector switch, scan history

- Scan Lab has a **crack detector** switch (Global threshold / Texture-aware) and a **Crack report** panel: per method, every crack next to the ground truth.
- Every finished scan is saved to `results/scans/<id>.json`, with all images, scores and reports, together with a one-page **inspection report** image `<id>.png`.
  - The **Scan history** panel lists saved scans, *Replay* restores them without the GPU, and *Report* opens the image.
  - Endpoints: `/api/scans`, `/api/scans/{id}` and `/api/scans/{id}/report.png`.
- Benchmark has two new charts: 08 (E9) and 09 (E10).
- **Verified live with headless Chrome:**
  - A drawn 3 px crack, 16 views: PhysiStruct Dice 0.94, χ² 0.83. Report: 1 crack, 11.3 mm. Truth: 2 cracks, 9.4 + 1.0 mm, because a pore splits the drawn stroke.
  - Textured material with the texture-aware detector: the U-Net's χ² was 525.
  - Replay works; there were no console errors.
- Tests: 23 pass (4 new in `tests/test_report.py`).

## Web demo: live physics check (Scan Lab)

- Every reconstruction in Scan Lab now shows its χ² against the measured projections (same definition as `scripts/consistency.py`). PhysiStruct's χ² is shown live as it fits.
- A material switch reproduces the E8 material (μ 0.6, inclusions 1.0, 8% texture) on the same drawn crack.
- **Verified live, drawn 3-px crack, 16 views, I₀ = 10⁴:**
  - Standard material: U-Net Dice 0.90 (χ² 1.14), PhysiStruct 0.89 (χ² 0.83), FBP 0.72 (χ² 11.5).
  - Unfamiliar material: U-Net 0.07 (**χ² 497**), PhysiStruct 0.42 (χ² 0.66), FBP 0.69.
- **Bug found and fixed:** the live phantom metadata has no μ_matrix (only the saved E8 files do), so the crack threshold assumed 1.0 and the whole 0.6 matrix was marked as crack. μ_matrix now comes from the material config.
- **Fixed an older bug:** re-entering Scan Lab threw a temporal-dead-zone error (`specImg` was used before its definition during mount), which stopped the page from loading.

## Phase 7: 3D (code ready)

- 3D projector tests pass (sphere chord, z-row mapping, exact agreement with 2D for z-invariant objects).
- 3D specimens are 128³ cylinders with 1–3 rough, curved penny-shaped cracks (1–2 voxels thick).
- 3D INR runs at about 75 ms/iteration with 0.5 GB of GPU memory.
- Baselines are slice-wise, which is exact for parallel beams.

## Environment note

- `pip install gradio` without a version picked Gradio 3.50, which downgraded numpy to 1.26 and broke scipy. Fixed with `pip install "gradio>=5" "numpy>=2.1,<2.8"` (Gradio 6.28).
