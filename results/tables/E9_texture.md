### E9: texture-aware crack detection

Crack Dice (1-px tolerance), I0 = 1e4. Global = original detector (mu < t x mu_matrix); texture-aware = mu < t x local matrix level (Gaussian scale 6.0 px, fixed in advance). Thresholds of both detectors tuned on val only; same reconstructions. p: paired Wilcoxon, texture vs global.


#### Standard test specimens (n = 20) · 16 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.765 | 0.757 | -0.007 | 0.0023 |
| SART | 0.785 | 0.723 | -0.062 | 1.9e-05 |
| SART+TV | 0.673 | 0.793 | +0.120 | 0.00026 |
| Plain INR | 0.689 | 0.789 | +0.100 | 0.00071 |
| PhysiStruct | 0.864 | 0.846 | -0.019 | 0.45 |
| PhysiStruct-Hybrid | 0.949 | 0.949 | -0.000 | 0.62 |

#### Crack networks · 16 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.672 | 0.662 | -0.010 | 0.0039 |
| SART | 0.747 | 0.661 | -0.086 | 0.002 |
| SART+TV | 0.647 | 0.726 | +0.079 | 0.002 |
| Plain INR | 0.641 | 0.723 | +0.082 | 0.002 |
| PhysiStruct | 0.837 | 0.821 | -0.017 | 0.0039 |
| PhysiStruct-Hybrid | 0.891 | 0.891 | -0.000 | 0.77 |

#### New, textured material · 16 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.571 | 0.576 | +0.004 | 0.28 |
| SART | 0.408 | 0.480 | +0.072 | 0.037 |
| SART+TV | 0.268 | 0.666 | +0.397 | 0.002 |
| Plain INR | 0.270 | 0.593 | +0.323 | 0.002 |
| PhysiStruct | 0.181 | 0.426 | +0.245 | 0.064 |
| PhysiStruct-Hybrid | 0.468 | 0.252 | -0.216 | 0.0039 |

#### Square specimen · 16 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.769 | 0.763 | -0.006 | 0.73 |
| SART | 0.777 | 0.724 | -0.053 | 0.084 |
| SART+TV | 0.677 | 0.753 | +0.076 | 0.084 |
| Plain INR | 0.727 | 0.774 | +0.048 | 0.084 |
| PhysiStruct | 0.913 | 0.875 | -0.038 | 0.7 |
| PhysiStruct-Hybrid | 0.917 | 0.921 | +0.004 | 0.16 |

#### Standard test specimens (n = 20) · 8 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.419 | 0.411 | -0.009 | 0.00029 |
| SART | 0.636 | 0.428 | -0.209 | 1.9e-06 |
| SART+TV | 0.658 | 0.539 | -0.119 | 6.3e-05 |
| Plain INR | 0.584 | 0.373 | -0.211 | 1.9e-06 |
| PhysiStruct | 0.694 | 0.572 | -0.122 | 0.0017 |
| PhysiStruct-Hybrid | 0.838 | 0.834 | -0.004 | 0.52 |

#### Crack networks · 8 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.456 | 0.453 | -0.003 | 0.02 |
| SART | 0.580 | 0.482 | -0.098 | 0.002 |
| SART+TV | 0.595 | 0.537 | -0.058 | 0.0039 |
| Plain INR | 0.561 | 0.452 | -0.109 | 0.002 |
| PhysiStruct | 0.648 | 0.466 | -0.182 | 0.002 |
| PhysiStruct-Hybrid | 0.688 | 0.681 | -0.007 | 0.014 |

#### New, textured material · 8 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.344 | 0.347 | +0.002 | 1 |
| SART | 0.224 | 0.270 | +0.046 | 0.084 |
| SART+TV | 0.253 | 0.479 | +0.226 | 0.0078 |
| Plain INR | 0.258 | 0.362 | +0.104 | 0.0039 |
| PhysiStruct | 0.156 | 0.334 | +0.177 | 0.16 |
| PhysiStruct-Hybrid | 0.371 | 0.181 | -0.190 | 0.0098 |

#### Square specimen · 8 views

| Method | Global | Texture-aware | Change | p |
|---|---|---|---|---|
| FBP | 0.467 | 0.462 | -0.005 | 0.0078 |
| SART | 0.568 | 0.457 | -0.111 | 0.0039 |
| SART+TV | 0.599 | 0.526 | -0.074 | 0.002 |
| Plain INR | 0.593 | 0.476 | -0.116 | 0.002 |
| PhysiStruct | 0.752 | 0.645 | -0.107 | 0.0059 |
| PhysiStruct-Hybrid | 0.661 | 0.638 | -0.023 | 1 |
