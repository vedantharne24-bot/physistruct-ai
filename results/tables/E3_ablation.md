### E3_ablation (test split)

Mean ± std over phantoms; best in bold. p: paired Wilcoxon signed-rank test on Dice (1px tol.) vs PhysiStruct (* p < 0.05, ** p < 0.01).

#### 16 views, I0=1e4  (n = 20 phantoms)

| Method | Dice (1px tol.) | Dice (strict) | PSNR (dB) | SSIM | Chamfer (px) | p vs PhysiStruct |
|---|---|---|---|---|---|---|
| **PhysiStruct** | 0.864 ± 0.085 | 0.699 ± 0.106 | 27.65 ± 1.54 | 0.853 ± 0.029 | 3.763 ± 3.609 | – |
| PhysiStruct − TV | 0.854 ± 0.103 | 0.679 ± 0.109 | 26.50 ± 1.36 | 0.732 ± 0.053 | 4.123 ± 4.310 | 0.368  |
| PhysiStruct − material prior | 0.852 ± 0.112 | 0.696 ± 0.110 | 26.95 ± 1.34 | 0.765 ± 0.034 | 3.211 ± 3.467 | 0.475  |
| PhysiStruct − support | **0.867 ± 0.091** | **0.709 ± 0.103** | **27.98 ± 1.56** | **0.892 ± 0.029** | **3.209 ± 3.199** | 0.869  |
| PhysiStruct, MSE instead of Poisson | 0.752 ± 0.115 | 0.582 ± 0.129 | 26.85 ± 1.36 | 0.686 ± 0.054 | 8.946 ± 5.361 | 1.91e-06 ** |
| Poisson data term only (no priors) | 0.761 ± 0.065 | 0.569 ± 0.064 | 25.16 ± 1.18 | 0.510 ± 0.049 | 5.136 ± 3.274 | 9.54e-06 ** |
| Plain INR | 0.689 ± 0.082 | 0.502 ± 0.068 | 24.61 ± 1.28 | 0.493 ± 0.049 | 7.752 ± 3.789 | 3.81e-06 ** |
