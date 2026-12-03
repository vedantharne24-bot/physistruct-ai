### E4_encoding (test split)

Mean ± std over phantoms; best in bold. p: paired Wilcoxon signed-rank test on Dice (1px tol.) vs PhysiStruct (* p < 0.05, ** p < 0.01).

#### 16 views, I0=1e4  (n = 20 phantoms)

| Method | Dice (1px tol.) | Dice (strict) | PSNR (dB) | SSIM | Chamfer (px) | p vs PhysiStruct |
|---|---|---|---|---|---|---|
| **PhysiStruct** | **0.864 ± 0.085** | 0.699 ± 0.106 | **27.65 ± 1.54** | 0.853 ± 0.029 | **3.763 ± 3.609** | – |
| Fourier features σ=5 (+ physics) | 0.816 ± 0.039 | 0.619 ± 0.016 | 24.02 ± 1.62 | 0.842 ± 0.036 | 5.351 ± 4.979 | 0.0625  |
| Fourier features σ=10 (+ physics) | 0.860 ± 0.074 | **0.708 ± 0.071** | 23.23 ± 1.55 | 0.797 ± 0.048 | 5.384 ± 5.244 | 0.438  |
| SIREN (+ physics) | 0.751 ± 0.067 | 0.560 ± 0.044 | 23.76 ± 1.88 | **0.867 ± 0.041** | 6.229 ± 9.111 | 0.0625  |
