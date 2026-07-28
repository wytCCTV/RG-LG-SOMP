# Stage 3 H2 / R_force 约束可行性预检

> 这是 Stage 3 开工前的小规模、固定 K 工作量预检，不是 E1/H1～H4
> 的正式实验。计时只用于排除明显空域；任何 `PASS` 都必须由动态路径事件实验
> 再验证 H1、H3、H4。

## 口径

- full 分母：128 个导频（pilot=1/4）的 all-pilot Full-SOMP，完整 Gram
  预计算，setup 不计 online 时延，Gram RAM 单独报告。
- local/scout：约 80% fit pilots 上直接候选相关，不预计算 Gram；计入候选构造、
  monitor 预测/残差和 all-pilot 最终 LS 重估。
- 周期重置用两种实现校正：fit-Gram+refit，以及完全不保存 Gram 的
  reference+refit；另保留“reset 恰等于 full 分母”的用户解析口径。
- 周期约定为每 `R_force` 帧恰有 1 帧 full，即 full 比例 `1/R_force`；
  最大连续非 full 帧数为 `R_force-1`。
- off-grid 主轨要求 `gcd(scout_stride,q)=1`；不互素的 stride 只可作为
  乐观下界诊断，不能进入最终候选域。
- H1 几何列按每帧累计搜索原子计数；expanded 帧同时计 local 和 expanded
  两次搜索。H2 主列采用实测 fit-Gram reset。

## 组件计时

| L | G | K | Full median ms | local-only ratio | local+scout ratio | Gram reset ratio | no-Gram reset ratio | Gram RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 204 | 816 | 4 | 2.3719 | 0.426 | 0.484 | 0.866 | 3.236 | 10 MiB |

上述 local-only 与 local+scout 都使用配置半径/stride；二者之差不能归因于
`R_force`。若用 `a=local+scout ratio`、暂设 reset ratio=1，则
`R_force=8` 的解析比为 `(7/8)a+1/8`。

## p_expand=0 的候选计数必要条件 + H2 候选

| L | G | K | radius | stride | R_force | atom ratio | latency ratio | max non-full run |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 204 | 816 | 4 | 4 | 15 | 16 | 0.164 | 0.508 | 15 |

## 能与不能从本预检推出的结论

- `candidate_count_necessary_condition_pass` 只表示候选原子计数下界未超
  0.35；H1 仍标记为未知，因为真实 local/expanded/full 路由率、支持覆盖
  和回退次数都必须由动态序列实测。
- `h2_pass_gram_reset` 表示在本机固定 K 工作量下存在时延候选；它不是
  1000 帧正式 median/P95/P99 结果。
- H4 在所有行均保持 `unknown_requires_event_experiment`。增大 `R_force`
  只把周期机制保证的最大非 full 连续长度从 `R_force-1` 放宽；不能据此
  计算 `Delta>3 dB` 灾难率或主动下调 H4。
- 使用周期 Gram reset 时 proposed 仍需保存 fit Gram，不能同时声称
  “无 Gram RAM”。若选择 memory-lean 路径，必须使用报告中的 no-Gram
  reset 时延，不能沿用 reset=full 的乐观解析值。

## 三条决策路径

1. 若 Blue 初标对应 G 上存在 `R_force<=16` 的候选：只把这些候选送入
   Stage 3 calibration，H1/H4 仍按原阈值实测。
2. 若只有 `R_force>=32` 可达 H2：可把 32/64 加入预注册搜索域，但不应
   先下调 H4；应先用出生/消失/跳变轨验证更长失锁上界是否仍满足 2%。
3. 若到 `R_force=64` 仍无 H2 候选：在实现完整 tune_gate 前冻结当前
   `median<=0.60×full` 主张，转为预注册的时延—内存双指标；不能在结果
   出来后临时更换分母或只报告内存。

完整网格和 expansion-rate 敏感性见 `h2_feasibility_grid.csv`；原始组件
计时见 `timing_components.csv`。

## 复现

```powershell
D:\miniconda\envs\uwa\python.exe scripts\precheck_stage3_feasibility.py --lengths 204
```

配置协议：`rg_lg_somp_mvp_v6`。
