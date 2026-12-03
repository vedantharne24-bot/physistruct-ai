### E6_seeds (test split)

Mean ± std over phantoms; best in bold. p: paired Wilcoxon signed-rank test on Dice (1px tol.) vs PhysiStruct (* p < 0.05, ** p < 0.01).

#### 16 views, I0=1e4  (n = 20 phantoms)

| Method | Dice (1px tol.) | Dice (strict) | PSNR (dB) | SSIM | Chamfer (px) | p vs PhysiStruct |
|---|---|---|---|---|---|---|
| **PhysiStruct** | 0.864 ± 0.085 | **0.699 ± 0.106** | **27.65 ± 1.54** | **0.853 ± 0.029** | 3.763 ± 3.609 | – |
| PhysiStruct, seed 1 | 0.848 ± 0.049 | 0.660 ± 0.053 | 26.64 ± 1.81 | 0.828 ± 0.033 | 2.710 ± 1.393 | 0.0625  |
| PhysiStruct, seed 2 | **0.865 ± 0.053** | 0.688 ± 0.067 | 26.78 ± 1.83 | 0.835 ± 0.040 | **2.336 ± 1.599** | 0.312  |
