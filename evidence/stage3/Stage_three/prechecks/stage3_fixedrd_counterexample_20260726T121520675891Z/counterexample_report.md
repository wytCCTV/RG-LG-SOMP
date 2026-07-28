# Fixed-RD 失锁反例报告(03 §29 第 4 项)

run_id: `stage3_fixedrd_counterexample_20260726T121520675891Z`  
schema: `stage3_fixedrd_counterexample_v1`

场景:rho=0.95、SNR=15 dB、K=4、pilot=0.25;每 seed 32 帧,帧间连续抖动 Uniform[-1/q,1/q];第 16 帧将 path[1] 跳至 ≥10 samples 之外(局部半径 4 细格 = 1 samples,扩张半径 12 细格 = 3 samples)。

| seed | 跳距 (samples) | RD 跳前 recall@1/q | RD 跳后 recall@1/q | 跳变径丢失帧数 / 跳后帧数 |
|---|---|---|---|---|
| 17 | 32.60 | 1.000 | 0.891 | 6 / 16 |
| 31 | 26.08 | 1.000 | 0.750 | 16 / 16 |
| 53 | 53.16 | 1.000 | 0.703 | 16 / 16 |
| 73 | 95.60 | 1.000 | 0.641 | 16 / 16 |
| 107 | 19.88 | 0.983 | 0.812 | 12 / 16 |

跳变后中位 NMSE:Full-SOMP -24.04 dB,Fixed-RD -10.82 dB。

这是 03 §29 第 4 项要求的演示性反例,不是 Stage-3 门;RG-LG-SOMP 的 scout/monitor/扩张/重置将在下一步实现后,必须在同一场景中把跳变径救回。