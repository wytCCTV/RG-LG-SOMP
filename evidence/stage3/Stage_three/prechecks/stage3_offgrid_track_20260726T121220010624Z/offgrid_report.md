# Stage-3 off-grid oracle 预检报告

run_id: `stage3_offgrid_track_20260726T121220010624Z`  
schema: `stage3_offgrid_precheck_v1`  
协议: `rg_lg_somp_mvp_v6`(参数全部取自冻结 mvp.yaml)

本预检不冻结任何 off-grid 门槛;门槛必须由 calibration 独立标定(03 §20.1)。CIR NMSE 对连续延迟真值无定义,故只报 active-band CFR。

## 逐 rho 汇总(off-grid 250 帧)

| rho | 帧数 | full median/P90 | cont-oracle median/P90 | grid-oracle median/P90 | basis gap median/P90 | search gap median/P90 | recall hard/diag |
|---|---|---|---|---|---|---|---|
| 0.80 | 125 | -23.77 / -22.30 | -30.01 / -28.74 | -23.05 / -20.86 | 6.75 / 9.38 | -0.00 / 0.23 | 0.922 / 1.000 |
| 0.95 | 125 | -23.71 / -22.01 | -29.97 / -28.69 | -23.22 / -20.81 | 6.69 / 9.83 | -0.00 / 0.00 | 0.940 / 1.000 |

## on-grid 重合 sanity

- 帧数 20,双 oracle 不重合帧数 0,最大 |gap| 6.39e-14 dB。

## 审计

- 真延迟总数 1000;最近细格 mod-q 计数 [234, 262, 266, 238](χ² p=0.362);分数残差 8-bin χ² p=0.733。
- scout(stride=15, offset=1):gcd(stride,q)=1,offset mod q=1,原子数 55;真延迟到最近 scout 原子距离 median/P90/max = 0.869/1.675/1.870 samples(理论最坏半格 1.875);各 mod-q 类平均距离 {'0': 0.9053326920454395, '1': 0.9139823178901437, '2': 0.9203032149788754, '3': 0.8250301755079219}。

## 解读边界

- `search_gap` 为 Full-SOMP 相对离散字典 oracle 的搜索损失;`basis_mismatch_gap` 为离散字典本身相对连续延迟的表示损失。
- 本预检使用全部 128 导频(与 E0 同口径);fit/monitor 拆分随 Stage-3 路由器引入。
- 每帧通道/噪声/延迟使用互相独立的确定性随机流(见 summary)。