# PhysiStruct AI

**Physics-Informed Implicit Neural Representations for Non-Destructive 3D Micro-Fracture Reconstruction**

PhysiStruct AI reconstructs hidden micro-cracks inside a material from a small number of X-ray projections (sparse-view CT). A neural field represents the specimen as a continuous attenuation map μ(x). It is fitted to each specimen's own measurements through a differentiable Beer–Lambert forward model, with a Poisson photon-noise likelihood and physics priors (TV, material phases, support). **No training data is needed.**

A hybrid variant, **PhysiStruct-Hybrid**, starts from a supervised U-Net estimate and refines it with the same physics fit, so the result stays consistent with the actual measurements.

## Quick start: the demo

```bash
.venv/Scripts/python server.py          # http://127.0.0.1:8000
```

The demo has five pages: Overview, Scan Lab, 3D Inspector, Benchmark and Method. Everything runs locally and offline, with all libraries vendored in `web/node_modules`.

- **Scan Lab:** draw a crack, choose the number of views and the dose, and watch FBP, SART+TV, the U-Net and PhysiStruct reconstruct it live on the GPU. Every result shows a χ² **physics check** against the measured projections. Switch the material to *Unfamiliar* (the E8 material) and the U-Net collapses with χ² ≈ 500, while PhysiStruct stays near 1. A **crack report** measures every detected crack (length, width, angle, position, in mm) next to the truth, a **crack detector** switch offers the texture-aware mode, and every scan is **saved automatically** to `results/scans/` with a one-page inspection report image; the **Scan history** panel replays any saved scan without the GPU.
- **Benchmark:** every experiment as interactive charts, including distribution shift, the physics check, texture-aware detection (E9) and crack-report accuracy (E10), plus a before/after specimen explorer.
- **3D Inspector:** a realistic cut-away specimen, X-ray-glass and volume-rendering modes, crack surfaces colored by their error against the truth, and slices.

The earlier Gradio demo (`python app.py`) is kept as a fallback.

## Status

| Phase | Content | Status |
|---|---|---|
| 0–3 | Environment; 2D + 3D cracked phantoms; parallel-beam CT simulator; tuned FBP / SART / SART+TV | done |
| 4–5 | INR (grid / Fourier / SIREN encodings); physics losses; tuning on val | done |
| 6 | 2D experiments E1–E6 (views, noise, ablation, encodings, detection limit, seeds) | done |
| 7 | 3D (15 test specimens) | done |
| 8 | Supervised U-Net baselines; PhysiStruct-Hybrid | done |
| 9 | E8 distribution shift (crack networks, other material, square specimen); measurement-consistency check | done |
| 10 | Futuristic web demo (`server.py` + `web/`) | done |
| 11 | Report and slides | report draft in `notes/report_draft.md`; 20-slide PowerPoint `presentation/PhysiStruct_AI_Final_Presentation.pptx` |
| 12 | Upgrades: texture-aware crack detection (E9), automatic crack report (E10), scan history and inspection reports | done |

## Key results (test split, crack Dice with 1-px tolerance)

| Setting | FBP | SART | SART+TV | Plain INR | U-Net-16 | U-Net-mixed | **PhysiStruct** | **Hybrid** |
|---|---|---|---|---|---|---|---|---|
| 2D, 8 views | 0.419 | 0.636 | 0.658 | 0.584 | 0.730 | 0.835 | 0.694 | **0.838** |
| 2D, 16 views | 0.765 | 0.785 | 0.673 | 0.689 | **0.973** | 0.955 | 0.864 | 0.949 |
| 2D, 32 views | 0.918 | 0.867 | 0.872 | 0.886 | **0.990** | 0.949 | 0.937 | 0.947 |
| 2D, 16 views, I₀ = 10³ | 0.085 | 0.207 | 0.152 | 0.174 | 0.099 | **0.585** | 0.400 | 0.515 |
| 3D, 8 views | 0.723 | 0.751 | 0.793 | 0.803 | – | – | **0.883** | – |

2D: n = 20, I₀ = 10⁴ unless stated. 3D: n = 15.

- **Among training-free methods, PhysiStruct is best in the sparse regime.** At 16 views it beats every baseline with p < 10⁻⁵, and in 3D at 8 views with p < 10⁻³. It also has the best PSNR/SSIM of the training-free methods at every 2D view count.
- **With 2,000 labelled specimens from the same distribution, a supervised U-Net is more accurate.** It can collapse under acquisition conditions it was not trained for: U-Net-16 drops to 0.099 at I₀ = 10³.
- **The hybrid matches the U-Net** while keeping every result consistent with the measurements, and is best at 8 views.
- **Distribution shift (E8, nothing re-tuned):** the U-Nets handle new crack shapes and a square specimen, but **collapse on an unfamiliar, textured material** (Dice 0.03–0.04). The hybrid is the most robust learned method there (0.468). PhysiStruct gives the most accurate image on the new material (PSNR 25.9 dB) and is best of all at 8 views on the square specimen (0.752). Its single global crack threshold, however, fails on textured material (0.181; 0.389 even with the best possible threshold).
- **Texture-aware detection (E9), a mode for textured materials:** a pixel is a crack when it is much darker than its *local* matrix level (Gaussian neighbourhood, 6 px, fixed in advance), not than one global value. Thresholds tuned on val only, same reconstructions. On the unseen textured material, 16 views: SART+TV 0.268 → 0.666, Plain INR 0.270 → 0.593, PhysiStruct 0.181 → 0.426 (p = 0.064, n = 10). It is a trade-off: on homogeneous material PhysiStruct is better with the global threshold (0.864 vs 0.846 at 16 views, 0.694 vs 0.572 at 8 views), and the hybrid loses on the textured material (0.468 → 0.252). So it is a mode to switch on for textured materials (`results/tables/E9_texture.md`).
- **Automatic crack report (E10):** every detected crack is measured (`physistruct/report.py`). At 16 views the report gives exactly the right number of cracks for 90% of test specimens with the hybrid, 80% with U-Net-mixed and 75% with PhysiStruct; median error of the total crack length 6%, 4% and 14% (`results/tables/E10_crack_report.md`).
- **Built-in trust check:** the χ² misfit between a reconstruction and its own scan needs no ground truth. PhysiStruct always stays at χ² ≈ 1. On the new material the U-Nets reach χ² = 190–530, so every one of their failures is flagged. In distribution they stay at ≤ 4 (`results/tables/consistency.md`).
- **Honest limits:** 1-px cracks at 8–16 noisy views, and a tie at 64 views. Data is synthetic, with a parallel-beam scanner.
- Full tables are in `results/tables/` and figures in `results/figs/`. The findings log is `notes/log.md`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
cd web && npm install && cd ..     # frontend libraries (three.js, KaTeX, fonts)
```

## Pipeline

```bash
python -m pytest tests -q                    # 23 physics / geometry / model / report checks

# data
python scripts/make_dataset.py               # 2D: 5 val + 20 test
python scripts/make_dataset_3d.py            # 3D: 2 val + 15 test (128^3)
python scripts/make_ood.py                   # E8 distribution-shift sets (3 x 10)
python scripts/unet_data.py --workers 4      # 2,000 U-Net training specimens

# tuning (val split only)
python scripts/tune_baselines.py
python scripts/tune_inr.py --config configs/physistruct_2d.yaml --tag phys16 \
    --grid loss.w_tv=0,3e-6,1e-5,3e-5 loss.w_mat=0,3e-3,1e-2,3e-2
python scripts/run_experiments.py --tune-thresholds

# 2D experiments
bash scripts/run_all_2d.sh                   # E1-E6
python scripts/unet_train.py --views 16 --I0 1e4 --tag unet16
python scripts/unet_train.py --views mixed --I0 mixed --tag unet_mixed
python scripts/unet_eval.py
bash scripts/run_hybrid_ood.sh               # hybrid + E8
python scripts/ood_analysis.py               # E8: fixed vs oracle crack threshold
python scripts/ood_contrast.py               # E8: threshold-free crack contrast / AUC
python scripts/consistency.py                # chi2 measurement consistency (test + E8)
python scripts/run_experiments.py --split val --exp E1_views --methods physistruct plain_inr hybrid --views 8 16
                                             # val reconstructions for tuning the texture-aware detector
python scripts/texture_detector.py           # E9: texture-aware crack detection
python scripts/crack_report_eval.py          # E10: accuracy of the automatic crack report
python scripts/make_tables.py && python scripts/make_figures.py

# 3D
python scripts/tune_3d.py --views 8 --grid loss.w_tv=0,3e-6,1e-5,3e-5 loss.w_mat=0,1e-2
python scripts/run_3d.py --tune --views 8 16
python scripts/run_3d.py --split test --views 8 16
python scripts/export_meshes.py --views 8 && python scripts/make_figures_3d.py
```

## Configurations

| Config | Model |
|---|---|
| `physistruct_2d.yaml` | **PhysiStruct:** grid INR + Poisson data term + TV + material-phase + support priors |
| `hybrid_2d.yaml` | **PhysiStruct-Hybrid:** U-Net warm start + anchor, then the same physics fit |
| `inr_grid_2d.yaml` | Plain INR: same network, MSE data term only |
| `inr_2d.yaml` | Fourier-feature MLP (encoding ablation) |
| `physistruct_3d.yaml` | 3D PhysiStruct on 128³ volumes |
| `experiments_2d.yaml` | Experiment matrix E1–E6 |
| `ood_2d.yaml` | E8 distribution-shift sets |
| `default_2d.yaml` / `default_3d.yaml` | Phantoms, CT geometry, splits, evaluation |

## Project layout

```
server.py           FastAPI server for the web demo (results API, 3D volumes/meshes, live-scan WebSocket)
web/                frontend: index.html, static/css, static/js (three.js scene, pages, charts)
app.py              earlier Gradio demo (fallback)
configs/            experiment configurations (YAML)
physistruct/
  phantoms.py       2D specimens (disk or square): cracks, pores, inclusions, texture
  phantoms3d.py     3D specimens: rough curved penny-shaped cracks in a cylinder
  ct.py             2D/3D ray geometry, differentiable projector, Poisson noise
  baselines.py      FBP (batched), SIRT/SART, SART+TV (slice-wise in 3D)
  model.py          INR: multi-resolution grid / Fourier / SIREN encodings, Softplus output
  losses.py         MSE / Poisson data terms; TV, material-phase, support priors
  train.py          per-specimen INR fitting (+ hybrid warm start / anchor)
  unet.py           supervised U-Net baseline and helpers
  runner.py         fit + evaluate one reconstruction
  metrics.py        PSNR, SSIM, crack Dice/IoU (strict and 1-px tolerance), Chamfer, per-crack detection,
                    global or texture-aware (local background) crack detection
  report.py         crack report (count, length, width, angle, position) + inspection report image
  data.py, viz.py   data loading, figures
scripts/            command-line entry points
tests/              unit and end-to-end checks (23)
notes/              log.md (findings, in order), report_draft.md
presentation/       PhysiStruct_AI_Final_Presentation.pptx (20 slides) and pptx_src/ (scripts that build it)
results/scans/      every live scan from the web demo (JSON + inspection report PNG)
```

## Design notes

- **Normalized units:** the domain is [-1, 1]² (or [-1, 1]³). The specimen is a disk (or cylinder) of radius 0.9 with matrix attenuation μ = 1.
- **No inverse crime:** data is simulated from 1024² (256³) phantoms with sub-rays per detector bin. Reconstruction and evaluation happen at 256² (128³).
- **Reproducible noise:** projections are stored clean, and Poisson noise is added at load time with a seed derived from (phantom, views, dose).
- **Fair evaluation:** every hyperparameter and crack threshold is tuned only on the `val` split, per view count, for all methods. Final numbers come from the `test` split. Distribution-shift tests use no re-tuning at all.
- **Pores** are also air-filled, so voxels within 2 px of a pore are excluded from crack metrics.
