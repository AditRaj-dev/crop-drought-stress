# Model benchmarks

Test scores come from the held-out test sets (`reports/metrics/`). Speed: one 224 px image, CPU, 2 threads, mean of 30 runs on this machine.

| Stage | Model | Test macro F1 | Accuracy | Key rates | Params (M) | File (MB) | CPU ms/image |
|---|---|---|---|---|---|---|---|
| stage1 | efficientnet_b0 | 0.991 | 0.991 | false-accept 0.4%, false-reject 1.3% | 4.0 | 16 | 20 |
| stage1 | mobilenet_v3_large | 0.997 | 0.997 | false-accept 0.4%, false-reject 0.2% | 4.2 | 17 | 14 |
| stage1 | resnet50 | 0.994 | 0.994 | false-accept 0.7%, false-reject 0.6% | 23.5 | 94 | 101 |
| stage2 | efficientnet_b0 | 1.000 | 1.000 | drought recall 1.000, precision 1.000 | 4.0 | 16 | 24 |
| stage2 | mobilenet_v3_large | 0.974 | 0.975 | drought recall 0.938, precision 1.000 | 4.2 | 17 | 15 |
| stage2 | resnet50 | 0.974 | 0.975 | drought recall 0.938, precision 1.000 | 23.5 | 94 | 75 |
