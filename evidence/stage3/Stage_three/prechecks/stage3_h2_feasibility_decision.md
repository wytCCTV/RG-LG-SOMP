# Stage 3 H2 可行性预检裁决（v6）

日期：2026-07-26  
协议：`rg_lg_somp_mvp_v6`  
性质：Stage 3 开工前的小规模必要性预检，不是 E1，也不是 H1～H4 的正式验收。

## 固定口径

- `L=204`、`q=4`、`G=816`；
- 标准 `1/4` comb 导频，`N_p=128`，其中 fit/monitor 为 `102/26`；
- 固定工作量 `T=4`、`K=4`；
- 候选：`radius=4`、`scout_stride=15`、`R_force=16`、
  `expanded_radius=12`、假定扩展率 `p_expand=0`；
- 30 次预热、100 次交错计时；Gram 构造时间不计入在线时延；
- H2 暂定门槛：相对 all-pilot Full-SOMP 的 median 时延比不高于 `0.60`。

## 数值结果

| 指标 | 数值 | 裁决 |
|---|---:|---|
| Full-SOMP median | 2.37190 ms | 分母 |
| local + scout / full | 0.48381 | 组件观测 |
| 周期累计原子比 | 0.16360 | 通过 `≤0.35` 必要条件 |
| 周期时延比，reset=full 解析口径 | 0.51607 | H2 候选 |
| 周期时延比，fit-Gram reset 实测 | **0.50771** | **通过 H2 预检** |
| 周期时延比，无 Gram reset 实测 | 0.65584 | 不通过 H2 |
| 最大连续非 full 帧 | 15 | 仅为周期机制上界 |

原始证据：

- [precheck_summary.json](h2_precheck_20260726_v6_core_final/precheck_summary.json)
- [h2_feasibility_grid.csv](h2_precheck_20260726_v6_core_final/h2_feasibility_grid.csv)
- [timing_components.csv](h2_precheck_20260726_v6_core_final/timing_components.csv)
- [自动报告](h2_precheck_20260726_v6_core_final/stage3_h2_feasibility_report.md)

## 裁决

1. 在当前 `K=4` 核心工作量下，`(radius, scout_stride, R_force,
   expanded_radius)=(4,15,16,12)` 是一个 **H2 的 Gram-reset 候选**；
   因而不能再把 H2 约束集直接判为空。
2. 该候选依赖保留 fit Gram；“无 Gram 内存”路线当前不满足 `0.60` 时延门，
   不能同时宣称 H2 和无 Gram RAM。
3. H1 仍需动态路由实验测量真实 local/expanded/full 比例；H4 仍需出生、消失、
   跳变事件实验测量灾难帧率。`p_expand=0` 只是最乐观预检，不构成 H1/H4 证据。
4. v5 E0仍因一个核心cell的oracle-gap P90超标而失败；v6 E0尚未用新种子
   正式确认。因此，即使H2存在候选，Stage 3仍不得开工，也不得开始调
   `tau_monitor/tau_scout`。

当前唯一有效 H2 预检目录为
`h2_precheck_20260726_v6_core_final/`；旧v4/interleaved及v5预检已删除。
