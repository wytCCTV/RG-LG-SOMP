# Stage-3 RG-LG-SOMP 路由器:实现、标定与预检记录

日期:2026-07-26。对应 03 手册 §8(算法)、§11(标定)与 §29 第 5 项;
上游证据:v6 E0/E0b PASS、off-grid 双 oracle 预检、Fixed-RD 失锁反例
(见 route.md 文首执行记录)。

## 1. 模块与接口契约

| 模块 | 职责 | 关键契约 |
|---|---|---|
| `rglg.estimators.router.rg_lg_somp` | 单帧路由:local+scout → monitor 门 → 一次定向扩张 → full 重置 → 全导频 refit | 候选估计只用 fit 行;monitor 行从不参与拟合;输出恒为 all-pilot refit 的物理 CIR |
| `rglg.estimators.router.RouterConfig` | 冻结参数容器 | `tau_monitor/tau_scout` 必须为正数——**唯一写入者是标定脚本**;未标定(null)直接抛错 |
| `rglg.estimators.router.RouterState` | 跨帧状态(03 §8.1) | split 之间必须换新实例;`valid_state=False` 强制 full |
| `rglg.estimators.reduced_dictionary.local_neighborhood` | 局部候选 | 03 §8.2 原样;边界截断、去重、排序 |
| `rglg.estimators.router.scout_grid` | 全局粗侦察 | 冻结 (stride=15, offset=1);gcd(15,q)=1、offset mod q≠0 |
| `rglg.signal.monitor.normalized_monitor_residual` | 风险分数 r_t | 分母 `N_mon·T·σ̂²+ε`(03 §8.4) |

数据流(每帧):`Y_all(128×T)` 按冻结拆分切出 `Y_fit(102×T)`/`Y_mon(26×T)`;
`A_all` 全导频归一化一次,`A_fit/A_mon` 是其行切片,`column_scales` 共享。

## 2. 实现方定义(手册未完全指定、在标定前冻结的三处)

1. **scout 分数**:`score = max_{g∈scout∖local} ‖A_fit[:,g]^H R_fit‖₂ /
   max_{k∈support} ‖A_fit[:,k]^H Y_fit‖₂`(残差上最强域外侦察相关 ÷ 观测上
   最强已选原子相关)。健康局部拟合时接近噪声底,新强径将其推向该径的相对
   幅度;定义写入 docstring,先于标定冻结。
2. **R_force 语义**:判定 `frames_since_full >= R_force−1`,即每 R_force 帧
   一个 full、连续 local ≤ R_force−1=15,与 H2 预检"最大连续非 full 帧 15"
   的冻结口径一致(03 §8.5 伪代码字面 `>=R_force` 会给出 16,存在一帧歧义,
   以 H2 口径为准)。
3. **状态继承**:仅当输出有限且 all-pilot refit 残差满足噪声一致性
   (`≤1.10·N_p·T·σ̂²`,复用冻结乘子)才继承支持,否则 `valid_state=False`
   → 下帧强制 full(03 §8.5 "只有有限且最终残差合格才继承支持"的落地)。

边界命中定义:local 集合连通段的端点(排除网格 0/G−1 截断)被选中即触发。
扩张中心 = 超阈域外 scout 原子 ∪ 被选中的边界原子 ∪ 上帧支持,半径
`expanded_radius=12`,并保留 scout;扩张至多一次,仍不安全则 full。

## 3. tau 标定记录(仅此脚本可写 mvp.yaml)

- 脚本:`scripts/calibrate_stage3_router.py`;证据:
  `Stage_Output/Stage_three/prechecks/stage3_tau_calibration_20260726T124458179927Z/`。
- 校准种子 **[211,223,227,229,233]**(与 v6 确认种子、E2 种子不相交);
  轨道混合 drift/jump/death/multi = 4/2/1/1(逼近 E1 注册混合),
  2 rho × 8 轨 × 16 帧 × 5 种子 = 1200 探测帧(40 事件帧)。
- 预注册网格:tau_monitor ∈ 安全帧 r 的分位 {0.80,0.85,0.90,0.95,0.975,0.99};
  tau_scout ∈ {0.25,0.5,0.75,1.0,1.5}。目标:最小化期望候选比;约束
  (03 §11.3):误接纳 ≤2%、事件升级召回 ≥80%、接受帧中位 Δ ≤0.5 dB。
- **选中(对抗复审修正后,权威):tau_monitor=1.324716(q0.95)、
  tau_scout=1.5**;FAR 误接纳 0.00%、事件召回 87.5%、中位 Δ=0.000 dB、
  期望候选比 0.507(升级帧保守计 full)。权威证据
  `stage3_tau_calibration_20260726T132323687213Z`;首跑
  `...124458179927Z`(tau=1.4261/q0.99)因误接纳分母语义错误
  (P(unsafe|accepted) 而非预注册的 FAR)被取代,保留不引用。
- tau_scout 在标定集上不可辨识(scout_score 全部 < 0.25 最小格),
  并列取最大值 1.5(最保守)并已记录;E1 中如 scout 通道从不触发,
  应在报告中说明其作用由 monitor 通道覆盖。
- 记录的近似假设:探测链以上帧 full-SOMP 支持为 support_prev;升级帧候选比
  计 1.0;两 CFR 均为 all-pilot refit 口径。

## 4. 预检结果(放行正式 E1 的依据,非 E1 判定)

证据:`Stage_Output/Stage_three/prechecks/stage3_router_rescue_h1h4_20260726T124827305383Z/`。

**A. 救回验证**(与 Fixed-RD 反例逐位相同的 5 条轨道):跳变帧升级 4/5
(另 1 条经 scout 直捕);跳后 recall@1/q = 0.994;跳后中位 NMSE
Full −24.04 / **RG-LG −23.64** / Fixed-RD −10.82 dB——Fixed-RD 的 13 dB
灾难被消除,RG-LG 距 Full 仅 0.4 dB。

**B. H1/H4 动态预检**(新种子 [307,311,313,317,331],E1 混合,1280 帧):

| 指标 | 值 | 目标 | 预检判定 |
|---|---|---|---|
| H1 平均候选比 | 0.342 | ≤0.35 | 通过(压线) |
| H4 相对灾难率 | 0.94% | ≤2% | 通过 |
| H4 事件升级召回 | 87.5% | ≥80% | 通过 |
| Fixed-RD 灾难率(对照) | 17.89% | RG-LG 应更低 | 通过 |

## 5. 与手册的偏差与遗留

- §8.5 伪代码的 R_force 字面语义与 H2 口径的一帧歧义:按 H2 口径实现并在
  §2 记录;建议在 03 中补一句话消歧。
- H1 候选比 0.342 压线:正式 E1(1000 帧、50% drift 主导混合)预计更低
  (drift 帧候选比 ≈0.16),但若 E1 超线,按 03 §13.4 只允许一次诊断循环。
- 跨帧增益链与事件注入仍在脚本内;E1 前应迁入 `rglg.signal.synthetic`
  并补单元测试。
- 计时(H2)未在本轮重测;E1 按 §17 计时协议单独执行。

## 6.5 对抗性多智能体复审记录(2026-07-26)

20 个复审/验证 agent、17 条初始发现、12 条被对抗验证反驳、5 条确认并已修复:

1. **[major] 标定误接纳率分母语义错误**:原实现用 P(unsafe|accepted),
   预注册 §11.3 语义为 FAR=|unsafe∩accepted|/|unsafe|。修正后可行域
   30→20 格,选点变为 q0.95/1.3247(见 §3)。
2. **[major] 缺 §11.1 绝对失败标签**:已补 absolute_failure_local/full 与
   unsafe_abs_or_rel;safe 集与门控均排除绝对失败帧。
3. **[major] router 缺 §8.6 第 3 级硬回退**:已补固定正则(λ=1e-3)
   ridge-LS 回退与 `hard_fallback` 审计字段;帧保留不删除。
4. **[minor] §11.3 时延约束无代理论证**:summary 已补"候选比单调代理 +
   H2 预检 0.50771≤0.60"论证,E1 §17 实测。
5. **[minor] 标定种子缺 scout 距离审计**:已补每帧 true_delays 与最小
   scout 距离入 CSV/summary(§8.3 要求)。

修正后权威预检 `stage3_router_rescue_h1h4_20260726T132351755789Z`:
救回 **5/5** 轨道当帧升级、跳后 recall 0.994、跳后中位 NMSE
Full −24.04 / RG-LG −23.74 / Fixed-RD −10.82 dB;H4 灾难率 0.86%、
事件召回 87.5%、Fixed-RD 对照 17.89%。**H1 预检口径 0.342→0.388,
超 0.35 目标**:16 帧短轨道的锚点+周期 full(2/16=12.5%)结构性抬高
该口径,正式 E1(1000 帧连续轨道、50% drift 主导)预计显著更低;
按纪律如实记录为进入 E1 的风险项,不调整阈值。首跑预检
`...124827305383Z`(旧 tau)保留不引用。

## 6. 复现命令

```powershell
cd C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\uwa-rg-lg-somp
D:\miniconda\envs\uwa\python.exe -B -m pytest -p no:cacheprovider -q
D:\miniconda\envs\uwa\python.exe -B scripts\calibrate_stage3_router.py
D:\miniconda\envs\uwa\python.exe -B scripts\precheck_stage3_router_rescue_h1h4.py
```
