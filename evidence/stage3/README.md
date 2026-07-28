 # Stage 3 frozen evidence snapshot

  归档日期：2026-07-28（Asia/Shanghai）

  ## 性质

  本目录是Stage 3完成后的远程归档快照。此次Git提交发生在实验运行之后，
  因此提交时间不能单独证明此前的预注册时间；协议文本、运行目录、配置哈希、
  源码快照和本目录清单共同构成审计链。

  ## 冻结判决

  - v5 E0/E0b：FAIL，永久保留。
  - v6 E0/E0b：PASS_WITH_BOUNDARY，核心2/2通过。
  - v6 E1@G=816：FAIL，正式两次运行均为4/6门通过。
  - v7 E1@G=1632：PASS，八个子门全部通过。
  - v8 E1@G=816：FAIL，7/8门通过，唯一失败为时延比0.687>0.60。

  ## 权威顺序

  1. 具体run目录中的summary JSON和正式报告；
  2. protocol_v7_aperture.md和protocol_v8_escalation.md；
  3. audit_v7v8_deviation_register.md；
  4. route.md文首和03手册第30节；
  5. now.md；
  6. Stage_three/README.md仅作索引，其中部分早期文字已经过时。

  ## 数据边界

  - blue_1.mat和blue_noise.mat未进入Git。
  - 外部数据通过DOI、文件大小、MD5和SHA-256标识。
  - 完整Stage_Output文件清单见manifests/stage_output_sha256.csv。