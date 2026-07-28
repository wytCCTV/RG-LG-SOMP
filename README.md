# uwa-rg-lg-somp

残差门控的局部—全局双字典 SOMP 水声 OFDM 信道估计（RG-LG-SOMP）。

## 当前进度

Step 1（系统模型与字典地基）和 Step 2（OMP/SOMP 基线）均已实现。当前活动
协议为 `rg_lg_somp_mvp_v6`：总pilot比例只保留`1/4`，使用每4个active
subcarrier放置一个导频的标准comb。E0全网格为
`rho(2) × SNR(4) × K(5)=40`个K分层，其中Stage 3硬准入核心为
`pilot=1/4、SNR=15 dB、K=4、全部rho`，共2层；其余38层是适用边界，
必须报告但不参与硬PASS。

- 正交 FFT/IFFT 与物理卷积尺度已分离；
- 原始字典表示物理 CIR 增益，不含错误的 `1/sqrt(nfft)`；
- DC 中心 active band 使用 NumPy raw bin，但保持 signed-frequency 顺序；
- 主导频为确定性的标准`comb`：128/512 active subcarriers、间隔4；同时对
  all/fit字典执行远距离相干硬检查；
- fit/monitor 使用频率分层位置切分；
- 字典返回列缩放，归一化估计可恢复为物理 CIR 系数；
- MMV monitor residual 的分母包含 `N_monitor * T`；
- OMP/SOMP 使用噪声能量一致性停止；`Kmax=8`仍是安全上限，不再被误当作
  正常停止机制；
- E0 同时保存 CFR/CIR 的 global、逐帧 median、灾难率、相对 oracle 差距、
  stop reason、最终残差和路径动态范围；
- `Pilot-LS-linear` 与欠定的 `DFT-LS-minnorm` 同时报出，任何结论不得泛化成
  “优于所有 LS”；
- 独立的 IFFT → CP → 时域线性卷积 → 去 CP → FFT 测试已加入。

v6的硬健康门逐个检查准入核心K-stratum：CFR灾难率不超过`5%`、
`P90(Full-SOMP − oracle CFR gap) <= 1.5 dB`、mean ±1 fine-grid support
recall 不低于 `0.90`。all/fit 远距离相干仍是独立硬门。满足核心而保留失败
边界时，状态写为 `PASS_WITH_BOUNDARY`，不是无条件 PASS。

band-exclusion已作废且已从代码/结果移除。前序正式v5 E0证据位于
`../Stage_Output/Stage_two/runs/e0_20260726T073353749592Z/`，结果为
**FAIL**：40/40层均已评估，核心3/4通过；唯一核心失败为
`rho=0.95、SNR=10 dB、K=4`，P90 oracle gap为`2.911754 dB`
（门槛`<=1.5 dB`），disaster rate为0、mean ±1 recall为1.0。边界29/36
失败；all/fit远端相干为`0.127404/0.243118`，均通过`0.40`门。
该v5判决永久保留，不以事后refinement改判。v6保持完整网格和所有健康阈值，
把`SNR=15 × K=4 × 全rho`预注册为规则矩形核心，并改用新种子
`[17,31,53,73,107]`重新确认。正式v6 E0尚未运行，Stage 3继续阻断；最终
裁决以仓库根目录`route.md`为准。

## 数学约定

工程数值变换使用 `norm="ortho"`。对于普通循环卷积，物理频响为

```text
H_phys = sqrt(nfft) * fft_norm(h) = fft(h)  # NumPy 默认未归一化 FFT
```

因此未归一化导频字典为

```text
A[m,g] = x_p[m] * exp(-j*2*pi*k_signed[m]*tau[g]/nfft)
```

其中公开索引仍是 NumPy raw bin `0..nfft-1`；构造分数延迟相位时会转换成 signed harmonic。

当 `normalize_columns=True` 时，函数返回 `(A, delays, column_scales)`。若
SOMP/LS 在单位列字典上得到 `z`，物理 CIR 系数为：

```python
h_physical = restore_physical_coefficients(z, column_scales_on_support)
```

必须先构造一次 `A_all`，再用相同位置切出 `A_fit` 和 `A_monitor`；不要分别构造并归一化。

## 验证

在 PowerShell 中：

```powershell
conda activate uwa
cd C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\uwa-rg-lg-somp
pytest
python scripts\verify_step1.py
```

预期：

- `pytest` 全部通过；
- 唯一pilot ratio为`1/4`，导频数128、signed-frequency间隔4；
- 标准comb的all/fit/monitor首个精确别名周期均为
  `1024 fine-grid points = 256 samples`，位于当前`L=204`
  （`G=816`）窗外；
- all/fit 的远距离相干均不超过配置阈值 `0.40`；
- 独立时域 OFDM 的两个相对误差均远小于 `1e-10`；
- unit impulse 最大误差远小于 `1e-12`；
- MMV monitor residual 精确为 `1`；
- 最后一行是 `STEP 1 VERIFICATION: PASS`。

E0 smoke 与正式重放：

```powershell
python scripts\run_e0.py --smoke
python scripts\run_e0.py
```

Smoke 样本不足时把核心健康明确写为 `SKIPPED_INSUFFICIENT_SAMPLE`，只验证
结构和执行链；正式命令才作统计准入。正式硬门失败时有意返回非零状态，但仍
完整保留隔离证据包。当前最新正式证据仍是v5 FAIL；v6尚待用新种子确认，最终
状态以`route.md`为准。
当前`L=204`是blue_1单文件初步值，状态为
`blue1_single_file_preliminary_pending_blue1_to10`，待 Blue 1–10 正式标定；
它不等于CP。H2交错计时只冻结一个预注册候选：
`radius=4, scout_stride=15, R_force=16, expanded_radius=12`。在
`K=4、p_expand=0`的小规模工作量下，fit-Gram周期时延比为`0.50771`
（通过`<=0.60`预检），无Gram路径为`0.65584`（失败）；H1/H4仍未知。
Stage 3必须增加off-grid主轨，同时保留on-grid sanity track，并在任何门控
阈值调节前先解除当前E0b阻断。
