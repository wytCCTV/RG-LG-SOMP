# Blue 1 有效 CIR 窗初步标定

- 状态：**PASS**
- 结论级别：**blue_1 单文件初步值；待 Blue 1–10 正式标定**
- 输入：`C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\blue_1.mat`
- MD5：`6776481ad636e40b1d6038fa37121fb7`
- 官方 unpack 源码 SHA-256：`639cd911663d1265b6da117595fe14cb4225b27b495d6a38916ad0c4eadc0127`

## 口径

- 存储轴：`h_hat=[2553, 12, 320]`，解释为 `(time_snapshot, hydrophone, delay_tap)`。
- 官方 unpack 输出轴：`[320, 12, 2553]`，解释为 `(delay, hydrophone, time_snapshot)`。
- 时间轴请求 `fs=fs_time=48.828125 Hz`，因此保留全部 2553 个快拍。
- 时延轴保持 `fs_delay=9765.625 Hz`；官方实现只重采样时间轴，未重采样 delay 轴。
- `buffer_left=buffer_right=0`，没有人为延长时延窗。
- 每个 CIR 找到累计能量首次达到 99% 的最小 tap 数，再取经验 higher 95% 分位。
- `n taps` 表示前缀索引 `[0,n-1]`；用于 L/G 的窗长按`n/fs_delay` 换算，8 kHz 的覆盖安全整数为`ceil(n*8000/fs_delay)`。末个入选 tap 的坐标另记为`(n-1)/fs_delay`，不把两种端点口径混用。

## 结果

| 聚合口径 | 观测数 | P95 native taps | P95 时长 (ms) | 8 kHz 覆盖安全样本数 |
|---|---:|---:|---:|---:|
| array 0（主口径） | 2553 | 249 | 25.4976 | 204 |
| 12 阵元能量先合并、逐快拍 | 2553 | 249 | 25.4976 | 204 |
| 12×快拍分别作为 CIR | 30636 | 253 | 25.9072 | 208 |

对照地，若跳过官方 unpack、直接在压缩 `h_hat` 上计算，array 0 得到 247 taps / 25.2928 ms / 203 samples @ 8 kHz；跨 12 阵元逐快拍先合能量得到 246 taps / 25.1904 ms / 202 samples。该差异来自 `phi_hat` 时延漂移的恢复，因此压缩域结果只作敏感性，不替代 replay-reference 主口径。

按主论文冻结的 `array_index=0` 口径，blue_1 的初步有效 CIR 长度为 **204 samples @ 8 kHz（25.4976 ms）**。这短于文件完整的 320 个 native taps（32.7680 ms，约 262.144 个 8 kHz 样本）。

## 边界

- 该数只用于当前 G/H2 可行性预检的 provisional 输入；不修改 `mvp.yaml`，也不冻结最终 L。
- CP 与 L 分开标定。候选 CP 覆盖率作为诊断输出，但本报告不据 blue_1 单文件冻结 CP。
- Blue 2–10 未参与；正式标定必须按同一代码和同一分位规则汇总 calibration split。

## 产物

- `calibration_summary.json`：完整机器可读口径、检查和结果。
- `snapshot_required_lengths.csv`：2553 个快拍的主口径及跨阵元敏感性。
- `array_sensitivity.csv`：12 个阵元各自的长度分位数。
