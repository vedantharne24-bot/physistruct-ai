### E8 follow-up: fixed vs oracle crack threshold

fixed = threshold tuned on the standard val split (the protocol). oracle = best single threshold for that set, chosen on the test set itself: an upper bound, not a claim. PSNR is threshold-free.


#### networks · 16 views (n = 10)

| Method | Dice fixed | Dice oracle (thr) | PSNR |
|---|---|---|---|
| fbp | 0.672 | 0.694 (0.3) | 12.35 |
| sart | 0.747 | 0.804 (0.75) | 19.75 |
| sart_tv | 0.647 | 0.804 (0.75) | 20.26 |
| plain_inr | 0.641 | 0.794 (0.75) | 19.97 |
| unet16 | 0.904 | 0.911 (0.2) | 23.94 |
| unet_mixed | 0.890 | 0.891 (0.3) | 22.69 |
| physistruct | 0.837 | 0.837 (0.9) | 21.59 |
| hybrid | 0.891 | 0.891 (0.85) | 23.29 |

#### networks · 8 views (n = 10)

| Method | Dice fixed | Dice oracle (thr) | PSNR |
|---|---|---|---|
| fbp | 0.456 | 0.460 (0.3) | 10.64 |
| sart | 0.580 | 0.641 (0.8) | 19.30 |
| sart_tv | 0.595 | 0.643 (0.8) | 19.61 |
| plain_inr | 0.561 | 0.606 (0.8) | 19.11 |
| unet16 | 0.602 | 0.604 (0.8) | 18.15 |
| unet_mixed | 0.679 | 0.682 (0.2) | 19.82 |
| physistruct | 0.648 | 0.648 (0.9) | 19.42 |
| hybrid | 0.688 | 0.688 (0.85) | 20.41 |

#### material · 16 views (n = 10)

| Method | Dice fixed | Dice oracle (thr) | PSNR |
|---|---|---|---|
| fbp | 0.571 | 0.624 (0.3) | 13.62 |
| sart | 0.408 | 0.653 (0.7) | 23.44 |
| sart_tv | 0.268 | 0.624 (0.75) | 25.76 |
| plain_inr | 0.270 | 0.636 (0.75) | 24.90 |
| unet16 | 0.027 | 0.031 (0.9) | 10.15 |
| unet_mixed | 0.040 | 0.262 (0.9) | 9.94 |
| physistruct | 0.181 | 0.389 (0.85) | 25.92 |
| hybrid | 0.468 | 0.581 (0.8) | 20.34 |
| physistruct_blind | 0.044 | 0.050 (0.3) | 7.18 |

#### material · 8 views (n = 10)

| Method | Dice fixed | Dice oracle (thr) | PSNR |
|---|---|---|---|
| fbp | 0.344 | 0.374 (0.3) | 12.98 |
| sart | 0.224 | 0.432 (0.75) | 23.85 |
| sart_tv | 0.253 | 0.393 (0.75) | 25.50 |
| plain_inr | 0.258 | 0.387 (0.8) | 24.06 |
| unet16 | 0.035 | 0.035 (0.9) | 9.20 |
| unet_mixed | 0.039 | 0.185 (0.9) | 9.95 |
| physistruct | 0.156 | 0.291 (0.85) | 24.83 |
| hybrid | 0.371 | 0.393 (0.8) | 18.21 |
| physistruct_blind | 0.040 | 0.044 (0.3) | 7.27 |

#### square · 16 views (n = 10)

| Method | Dice fixed | Dice oracle (thr) | PSNR |
|---|---|---|---|
| fbp | 0.769 | 0.769 (0.4) | 12.12 |
| sart | 0.777 | 0.803 (0.75) | 23.52 |
| sart_tv | 0.677 | 0.787 (0.75) | 24.56 |
| plain_inr | 0.727 | 0.834 (0.75) | 24.55 |
| unet16 | 0.941 | 0.950 (0.7) | 18.17 |
| unet_mixed | 0.917 | 0.922 (0.7) | 22.84 |
| physistruct | 0.913 | 0.913 (0.9) | 28.42 |
| hybrid | 0.917 | 0.920 (0.8) | 26.47 |

#### square · 8 views (n = 10)

| Method | Dice fixed | Dice oracle (thr) | PSNR |
|---|---|---|---|
| fbp | 0.467 | 0.473 (0.3) | 7.61 |
| sart | 0.568 | 0.644 (0.8) | 23.55 |
| sart_tv | 0.599 | 0.647 (0.8) | 24.32 |
| plain_inr | 0.593 | 0.619 (0.8) | 23.85 |
| unet16 | 0.514 | 0.513 (0.9) | 10.89 |
| unet_mixed | 0.584 | 0.610 (0.25) | 17.04 |
| physistruct | 0.752 | 0.751 (0.9) | 25.28 |
| hybrid | 0.661 | 0.661 (0.85) | 20.78 |
