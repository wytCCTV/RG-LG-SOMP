# 本 run 的协议定位:纯实现计时修正测量,不是第三次 Gate E1 判定

日期:2026-07-26。依据 route.md §4 决策点"继续工程化后重测"选项执行;
03 §13.4 的一次诊断循环配额已被 `e1_...134132 → e1_...134908` 用尽,
因此本 run **不判门、不改写 v6 E1 的 FAIL 判决**,只提供修正后的时延测量。

## 1. 改了什么(纯实现,零语义)

四路复查(方法论/接口/数据取证/代码现状,共 4 个深读 agent)定位三处实现空转,
全部落在共享 SOMP 核心(03 §8.4 要求所有变体同一核心,Full-SOMP 分母同步受益):

1. `greedy.py` `_somp_impl`:候选受限调用此前无条件计算**全 G 列匹配滤波**
   `A^H Y`(454µs,候选限定只需 43µs)→ 改为只算候选列(散布到全宽缓冲,
   更新式索引不变);全字典调用路径逐位不变。
2. `greedy.py`:每次调用对整块字典矩阵重复 `astype+isfinite` 校验(~100µs)
   → workspace 矩阵在构造时已校验并冻结只读,信任跳过。
3. `run_e1_mvp.py`:RG-LG 行新增审计落盘列(monitor_residual、boundary_hit、
   scout_hit、scout_score、final_noise_consistent、stop_reason、fit_condition、
   iterations),修正过时 docstring;`run_e5_scale_sweep.py` 清理未用导入。

冻结参数逐项未动:tau_monitor=1.324716、tau_scout=1.5、radius=4、
expanded_radius=12、stride=15、offset=1、R_force=16、种子 [17,31,53,73,107]、
六门阈值、G=816。

## 2. 等价性验证(通过)

- 109/109 pytest(108 项原有 + 新增 `test_candidate_restricted_precomputed_matches_reference`);ruff 全绿。
- 本 run 与权威 run `e1_20260726T134908229204Z` 逐帧对比:全部 5000 行的
  nmse_db、delta_vs_full_db、candidate_ratio、recall_diag、absolute_failure、
  mode、escalated、hard_fallback **逐位一致**;gate1/3/4/5/6 数值不变。
  路由决策未受任何影响,本 run 是纯计时修正。

## 3. 测量结果

| 量 | 权威 run(修正前) | 本 run(修正后) |
|---|---:|---:|
| gate2 中位时延比 | 1.2263 | **0.9014**(仍 >0.60,FAIL 不变) |
| local 帧中位/比值 | 2.2484 ms / 0.869 | 1.4114 ms / **0.619** |
| expanded 帧中位 | 5.2180 ms | 3.0304 ms |
| full 帧中位 | 3.3038 ms | 2.5427 ms |
| Full-SOMP 中位(分母) | 2.5868 ms | 2.2806 ms |
| Fixed-RD 比值 | 0.518 | 0.543 |

## 4. 剩余差距的归因(供后续裁决)

gate2 在 G=816 的剩余差距不再是实现空转,而是两项冻结语义:

- **升级率 53.9%**(local/expanded/full = 461/274/265),中位帧落在升级帧上。
  新增审计列首次给出触发构成:boundary_hit 30.8%、状态失效
  (noise 一致性 1.10 对 off-grid 残差地板过紧,清空支持→下帧强制 full)14.8%、
  monitor>τ 10.8%、scout 0%(τ_scout=1.5 从未触发,其功能由 monitor/boundary 覆盖)。
- **local 帧安全开销地板 0.619**:monitor 残差、scout 相关、全导频 refit
  是方法自身的设计成本,小 G 下无法摊薄(Fixed-RD 无这些机制,0.543)。

同日 E5 重测(`stage3_e5_scale_sweep_20260726T150944772317Z`)显示修正后
0.60 门在 **G≥1632 通过**(0.479/0.314/0.266),推翻"渐近 0.74 不可达"结论;
大 G 精度警报(G=3264 Δ 中位 1.54 dB,200 帧小样本、tau 未按规模重标定)仍在,
规模条件主张正式化前须大样本+按该 G 重标定复核(03 §11.2 单因素结构修订通道)。

## 5. 遗留实现事项(未在本 run 处理)

- `greedy.py` condition 语义:condition_number 停止时记录的是被拒 trial 的
  条件数,router 据此判 unsafe——本次 1000 帧未触发(cond max ~3.5),
  属潜伏项,留待 v7 结构修订一并处理。
- E1 计时边界不对称(Full/RD 的 refit_cfr 在计时外、router 的 refit 在计时内,
  影响约 ±0.04-0.06):维持与 H2 预检一致的现状口径,未改。
