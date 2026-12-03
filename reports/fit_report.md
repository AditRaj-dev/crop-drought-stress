# Over/underfitting report

Macro F1 on each split (train scored without augmentation). Losses are at the best epoch.

| Stage | Model | Train F1 | Val F1 | Test F1 | Train loss | Val loss | Best / last epoch | Verdict |
|---|---|---|---|---|---|---|---|---|
| stage1 | efficientnet_b0 | 1.000 | 0.984 | 0.991 | 0.209 | 0.231 | 11 / 14 | good fit |
| stage1 | mobilenet_v3_large | 0.999 | 0.988 | 0.997 | 0.217 | 0.230 | 3 / 9 | good fit |
| stage1 | resnet50 | 0.995 | 0.988 | 0.994 | 0.281 | 0.237 | 0 / 6 | good fit |
| stage2 | efficientnet_b0 | 0.978 | 1.000 | 1.000 | 0.285 | 0.336 | 26 / 32 | good fit |
| stage2 | mobilenet_v3_large | 0.978 | 0.960 | 0.974 | 0.301 | 0.352 | 4 / 14 | good fit |
| stage2 | resnet50 | 1.000 | 0.956 | 0.974 | 0.469 | 0.458 | 3 / 16 | mild overfit (gap 0.044) |

Curves: `reports/figures/curves_<stage>_<model>.png`.
