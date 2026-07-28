# -*- coding: utf-8 -*-
"""第三轮取证:预注册前的最后数值核对。"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd

ROOT = r"C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\Stage_Output\Stage_three"
q8 = pd.read_csv(ROOT + r"\prechecks\stage3_g1632_tau_precision_20260726T154508553320Z\calibration_probe_frames.csv")
q4 = pd.read_csv(ROOT + r"\prechecks\stage3_tau_calibration_20260726T132323687213Z\calibration_probe_frames.csv")
key = ["seed", "rho", "track", "frame"]
pair = q8.merge(q4[key + ["nmse_full_db"]], on=key, suffixes=("", "_q4"))
anch = pair.nmse_local_db - pair.nmse_full_db_q4
same = pair.delta_cfr_db
conj_unsafe = pair.absolute_failure_local | ((same > 3) & (anch > 3))
QUANTS = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]
safe_anchor = pair[(~pair.is_event) & (anch <= 0.5) & (~pair.absolute_failure_local)]
tau_c = {f"q{c:g}": float(np.quantile(safe_anchor.monitor_residual, c)) for c in QUANTS}

print("== A. q8 conjunction 口径统计(v7 gate4b 预估用) ==")
print(f"conjunction unsafe 总数 {int(conj_unsafe.sum())}"
      f"(非事件 {int((conj_unsafe & ~pair.is_event).sum())},"
      f"占全部帧 {float(conj_unsafe.mean()):.4f})")
for qn, tm in tau_c.items():
    esc = ((pair.monitor_residual > tm) | pair.boundary_hit
           | ~np.isfinite(pair.monitor_residual))
    far_conj = float((conj_unsafe & ~esc).sum()) / int(conj_unsafe.sum())
    print(f"  {qn}({tm:.3f}): conjunction-FAR={far_conj:.3f},"
          f" 升级率={float(esc.mean()):.3f},"
          f" boundary_hit 率={float(pair.boundary_hit.mean()):.3f}")

print("\n== B. q8 绝对失败帧明细(FAR 标签核) ==")
af = pair[pair.absolute_failure_local]
print(af[["kind", "frame", "is_event", "monitor_residual", "boundary_hit",
          "nmse_local_db", "delta_cfr_db"]].to_string(index=False))

print("\n== C. q4 绝对口径 + v8 谓词(无 boundary)可行性 ==")
af4 = q4[q4.absolute_failure_local]
print(f"q4 绝对失败帧 {len(af4)}:")
print(af4[["kind", "frame", "is_event", "monitor_residual", "boundary_hit",
           "nmse_local_db", "delta_cfr_db"]].to_string(index=False))
safe_q4 = q4[(~q4.is_event) & (q4.delta_cfr_db <= 0.5)
             & (~q4.absolute_failure_local)]
for c in QUANTS:
    tm = float(np.quantile(safe_q4.monitor_residual, c))
    esc = (q4.monitor_residual > tm) | ~np.isfinite(q4.monitor_residual)
    n_af = len(af4)
    far_abs = float((q4.absolute_failure_local & ~esc).sum()) / n_af if n_af else 0.0
    ev_resc = q4.is_event & (q4.kind != "death")
    rec = float((ev_resc & esc).sum()) / int(ev_resc.sum())
    acc = ~esc
    med_same = float(q4.loc[acc, "delta_cfr_db"].median())
    ratio = float(np.where(acc, q4.local_candidate_ratio, 1.0).mean())
    print(f"  q{c:g}({tm:.3f}): FAR(abs)={far_abs:.3f} recall(剔death)={rec:.3f}"
          f" medΔ={med_same:.3f} E[cand]={ratio:.3f} 升级率={float(esc.mean()):.3f}")

print("\n== D. death 事件帧全明细(两个尺度,召回语义证据) ==")
for name, df in (("q8", pair), ("q4", q4)):
    d = df[(df.kind == "death") & df.is_event]
    print(f"[{name}] death 事件帧 {len(d)}:Δ_same 分布 "
          f"p50={d.delta_cfr_db.median():.3f} max={d.delta_cfr_db.max():.3f};"
          f" 绝对失败 {int(d.absolute_failure_local.sum())};"
          f" monitor p50={d.monitor_residual.median():.3f} "
          f"max={d.monitor_residual.max():.3f}")

print("\n== E. q8 死亡轨道事件后帧(stale 支持是否有害) ==")
post = pair[(pair.kind == "death") & (pair.frame > 8)]
print(f"death 轨道 f>8 帧 {len(post)}:Δ_same p50={post.delta_cfr_db.median():.3f}"
      f" p90={post.delta_cfr_db.quantile(.9):.3f} max={post.delta_cfr_db.max():.3f};"
      f" 绝对失败 {int(post.absolute_failure_local.sum())}")

print("\n== F. e1@816 v8 预估:monitor-only 升级率与候选比 ==")
e1 = pd.read_csv(ROOT + r"\runs\e1_20260726T150658907076Z\e1_frame_results.csv")
rt = e1[e1.method == "RG-LG-SOMP"]
loc = rt[rt["mode"] == "local"]
print(f"local 帧候选比 p50={loc.candidate_ratio.median():.4f}")
mono = rt[(rt.monitor_residual > 1.324716)]
print(f"monitor>tau(1.3247) 帧数(全部 mode,含扩后复测):{len(mono)}")
print(f"事件帧 monitor 分布:p50="
      f"{rt[rt.is_event].monitor_residual.median():.2f} "
      f"min={rt[rt.is_event].monitor_residual.min():.3f}")
