### E8 follow-up: threshold-free crack separability (16 views)

gt = ground truth at reconstruction resolution. AUC = P(crack pixel darker than matrix pixel).


#### networks (n = 10)

| Method | Crack contrast | Matrix std | CNR | AUC |
|---|---|---|---|---|
| gt | 0.947 | 0.026 | 36.6 | 1.000 |
| fbp | 0.689 | 0.313 | 2.2 | 0.912 |
| sart | 0.337 | 0.092 | 3.7 | 0.979 |
| sart_tv | 0.326 | 0.077 | 4.3 | 0.984 |
| plain_inr | 0.293 | 0.080 | 3.7 | 0.983 |
| unet_mixed | 0.527 | 0.039 | 13.4 | 0.940 |
| physistruct | 0.312 | 0.040 | 7.9 | 0.987 |
| hybrid | 0.513 | 0.032 | 16.2 | 0.980 |

#### material (n = 10)

| Method | Crack contrast | Matrix std | CNR | AUC |
|---|---|---|---|---|
| gt | 0.883 | 0.072 | 12.3 | 1.000 |
| fbp | 0.619 | 0.313 | 2.0 | 0.888 |
| sart | 0.318 | 0.109 | 2.9 | 0.941 |
| sart_tv | 0.297 | 0.088 | 3.4 | 0.950 |
| plain_inr | 0.290 | 0.094 | 3.1 | 0.940 |
| unet_mixed | 0.370 | 0.159 | 2.3 | 0.903 |
| physistruct | 0.249 | 0.076 | 3.3 | 0.941 |
| hybrid | 0.326 | 0.114 | 2.9 | 0.935 |

#### square (n = 10)

| Method | Crack contrast | Matrix std | CNR | AUC |
|---|---|---|---|---|
| gt | 0.909 | 0.025 | 36.4 | 1.000 |
| fbp | 0.683 | 0.236 | 2.9 | 0.964 |
| sart | 0.357 | 0.075 | 4.7 | 0.994 |
| sart_tv | 0.344 | 0.060 | 5.8 | 0.996 |
| plain_inr | 0.391 | 0.066 | 5.9 | 0.996 |
| unet_mixed | 0.696 | 0.033 | 21.0 | 0.976 |
| physistruct | 0.639 | 0.033 | 19.3 | 0.996 |
| hybrid | 0.649 | 0.030 | 21.7 | 0.990 |
