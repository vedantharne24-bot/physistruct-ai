### E10: accuracy of the automatic crack report (test, n = 20, I0 = 1e4)

Field of view 20 mm (0.078 mm per pixel). Count: share of specimens with exactly the right number of cracks, and mean absolute count error. Length: median relative error of the total crack length.


#### 16 views

| Method | Right count | Count error | Length error (median) | Length error (mean) |
|---|---|---|---|---|
| FBP | 40% | 0.90 | 33% | 33% |
| SART+TV | 20% | 2.10 | 25% | 38% |
| U-Net (mixed) | 80% | 0.25 | 4% | 12% |
| PhysiStruct | 75% | 0.25 | 14% | 24% |
| PhysiStruct-Hybrid | 90% | 0.10 | 6% | 14% |

#### 8 views

| Method | Right count | Count error | Length error (median) | Length error (mean) |
|---|---|---|---|---|
| FBP | 5% | 7.20 | 86% | 75% |
| SART+TV | 25% | 1.30 | 33% | 46% |
| U-Net (mixed) | 65% | 0.50 | 15% | 23% |
| PhysiStruct | 40% | 1.25 | 35% | 35% |
| PhysiStruct-Hybrid | 65% | 0.45 | 15% | 24% |

Ground truth: 40 cracks in 20 specimens, total length 219 mm (mean 10.9 mm per specimen).
