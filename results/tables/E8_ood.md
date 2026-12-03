### E8: distribution shift (no re-tuning; thresholds from the standard val split)

Crack Dice (1px tolerance), mean ± std over specimens; p: paired Wilcoxon vs PhysiStruct.


#### networks: Crack networks: 4-7 long, straighter, often branched cracks · 16 views (n = 10)

| Method | Dice (tol.) | Dice (strict) | PSNR | p vs PhysiStruct |
|---|---|---|---|---|
| fbp | 0.672 ± 0.042 | 0.516 | 12.35 | 0.00195 |
| sart | 0.747 ± 0.026 | 0.572 | 19.75 | 0.00195 |
| sart_tv | 0.647 ± 0.022 | 0.465 | 20.26 | 0.00195 |
| plain_inr | 0.641 ± 0.024 | 0.461 | 19.97 | 0.00195 |
| unet16 | 0.904 ± 0.032 | 0.757 | 23.94 | 0.00195 |
| unet_mixed | 0.890 ± 0.058 | 0.760 | 22.69 | 0.00391 |
| physistruct | 0.837 ± 0.040 | 0.659 | 21.59 | – |
| hybrid | 0.891 ± 0.057 | 0.755 | 23.29 | 0.00195 |

#### networks: Crack networks: 4-7 long, straighter, often branched cracks · 8 views (n = 10)

| Method | Dice (tol.) | Dice (strict) | PSNR | p vs PhysiStruct |
|---|---|---|---|---|
| fbp | 0.456 ± 0.017 | 0.328 | 10.64 | 0.00195 |
| sart | 0.580 ± 0.023 | 0.423 | 19.30 | 0.00195 |
| sart_tv | 0.595 ± 0.023 | 0.436 | 19.61 | 0.00195 |
| plain_inr | 0.561 ± 0.021 | 0.410 | 19.11 | 0.00195 |
| unet16 | 0.602 ± 0.045 | 0.465 | 18.15 | 0.00977 |
| unet_mixed | 0.679 ± 0.066 | 0.531 | 19.82 | 0.0645 |
| physistruct | 0.648 ± 0.045 | 0.484 | 19.42 | – |
| hybrid | 0.688 ± 0.062 | 0.539 | 20.41 | 0.0195 |

#### material: Different material: matrix mu = 0.6, inclusions mu = 1.0, 8% texture · 16 views (n = 10)

| Method | Dice (tol.) | Dice (strict) | PSNR | p vs PhysiStruct |
|---|---|---|---|---|
| fbp | 0.571 ± 0.223 | 0.440 | 13.62 | 0.00195 |
| sart | 0.408 ± 0.194 | 0.292 | 23.44 | 0.00195 |
| sart_tv | 0.268 ± 0.153 | 0.177 | 25.76 | 0.00195 |
| plain_inr | 0.270 ± 0.159 | 0.185 | 24.90 | 0.00195 |
| unet16 | 0.027 ± 0.017 | 0.015 | 10.15 | 0.00195 |
| unet_mixed | 0.040 ± 0.026 | 0.022 | 9.94 | 0.00195 |
| physistruct | 0.181 ± 0.132 | 0.120 | 25.92 | – |
| hybrid | 0.468 ± 0.220 | 0.360 | 20.34 | 0.00195 |
| physistruct_blind | 0.044 ± 0.042 | 0.025 | 7.18 | 0.00195 |

#### material: Different material: matrix mu = 0.6, inclusions mu = 1.0, 8% texture · 8 views (n = 10)

| Method | Dice (tol.) | Dice (strict) | PSNR | p vs PhysiStruct |
|---|---|---|---|---|
| fbp | 0.344 ± 0.138 | 0.247 | 12.98 | 0.00195 |
| sart | 0.224 ± 0.134 | 0.151 | 23.85 | 0.00391 |
| sart_tv | 0.253 ± 0.154 | 0.170 | 25.50 | 0.00391 |
| plain_inr | 0.258 ± 0.167 | 0.179 | 24.06 | 0.00391 |
| unet16 | 0.035 ± 0.024 | 0.021 | 9.20 | 0.00391 |
| unet_mixed | 0.039 ± 0.026 | 0.022 | 9.95 | 0.00391 |
| physistruct | 0.156 ± 0.106 | 0.101 | 24.83 | – |
| hybrid | 0.371 ± 0.201 | 0.277 | 18.21 | 0.00781 |
| physistruct_blind | 0.040 ± 0.031 | 0.023 | 7.27 | 0.00391 |

#### square: Square specimen (half-width 0.62) instead of a disk · 16 views (n = 10)

| Method | Dice (tol.) | Dice (strict) | PSNR | p vs PhysiStruct |
|---|---|---|---|---|
| fbp | 0.769 ± 0.283 | 0.624 | 12.12 | 0.00586 |
| sart | 0.777 ± 0.138 | 0.607 | 23.52 | 0.00195 |
| sart_tv | 0.677 ± 0.062 | 0.487 | 24.56 | 0.00195 |
| plain_inr | 0.727 ± 0.042 | 0.532 | 24.55 | 0.00195 |
| unet16 | 0.941 ± 0.055 | 0.810 | 18.17 | 0.232 |
| unet_mixed | 0.917 ± 0.077 | 0.807 | 22.84 | 1 |
| physistruct | 0.913 ± 0.075 | 0.745 | 28.42 | – |
| hybrid | 0.917 ± 0.076 | 0.785 | 26.47 | 1 |

#### square: Square specimen (half-width 0.62) instead of a disk · 8 views (n = 10)

| Method | Dice (tol.) | Dice (strict) | PSNR | p vs PhysiStruct |
|---|---|---|---|---|
| fbp | 0.467 ± 0.179 | 0.359 | 7.61 | 0.00195 |
| sart | 0.568 ± 0.099 | 0.425 | 23.55 | 0.00391 |
| sart_tv | 0.599 ± 0.081 | 0.451 | 24.32 | 0.00391 |
| plain_inr | 0.593 ± 0.091 | 0.450 | 23.85 | 0.00195 |
| unet16 | 0.514 ± 0.178 | 0.416 | 10.89 | 0.00195 |
| unet_mixed | 0.584 ± 0.315 | 0.476 | 17.04 | 0.0645 |
| physistruct | 0.752 ± 0.149 | 0.596 | 25.28 | – |
| hybrid | 0.661 ± 0.242 | 0.535 | 20.78 | 0.0645 |
