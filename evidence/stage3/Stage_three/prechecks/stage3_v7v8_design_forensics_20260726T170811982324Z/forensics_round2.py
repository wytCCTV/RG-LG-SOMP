# -*- coding: utf-8 -*-
"""第二轮取证:①q8 锚定安静尾巴构成;②v8 谓词(去 boundary)下 q4 标定可行性;
③death 剔除后的召回;④组合口径变体的可行域。仍然只读 CSV。"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd

ROOT = r"C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\Stage_Output\Stage_three"
q8 = pd.read_csv(ROOT + r"\prechecks\stage3_g1632_tau_precision_20260726T154508553320Z\calibration_probe_frames.csv")
q4 = pd.read_csv(ROOT + r"\prechecks\stage3_tau_calibration_20260726T132323687213Z\calibration_probe_frames.csv")
key = ["seed", "rho", "track", "frame"]
pair = q8.merge(q4[key + ["nmse_full_db", "nmse_local_db"]], on=key, suffixes=("", "_q4"))
anch = pair.nmse_local_db - pair.nmse_full_db_q4
unsafe_anchor = pair.absolute_failure_local | (anch > 3.0)
QUANTS = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]

print("=" * 70)
print("① q8 锚定口径非事件 unsafe(安静尾巴)构成")
print("=" * 70)
tail = pair[unsafe_anchor & ~pair.is_event].copy()
tail["anchored_delta"] = anch[tail.index]
print(f"共 {len(tail)} 帧")
print("kind 分布:", tail.kind.value_counts().to_dict())
print("frame 分布:", tail.frame.value_counts().sort_index().to_dict())
print("rho 分布:", tail.rho.value_counts().to_dict())
cols = ["kind", "frame", "monitor_residual", "boundary_hit",
        "delta_cfr_db", "anchored_delta", "nmse_local_db", "nmse_full_db"]
print(tail[cols].sort_values("anchored_delta", ascending=False)
      .to_string(index=False))
# 事件后邻近帧?event@8
tail["post_event"] = (tail.frame > 8) & (tail.kind != "drift")
print(f"\n事件轨道 f>8(事件后)帧数:{int(tail.post_event.sum())}/{len(tail)}")
# 时间聚簇:同一轨道连续帧?
tail["tid"] = (tail.seed.astype(str) + "/" + tail.rho.astype(str) + "/"
               + tail.track.astype(str))
runs = tail.groupby("tid").frame.apply(
    lambda s: ";".join(map(str, sorted(s))))
print("按轨道的帧列表:")
print(runs.to_string())

print()
print("=" * 70)
print("② v8 谓词(escalate = monitor|scout|~finite,无 boundary)下 q4 网格")
print("=" * 70)
same_unsafe_q4 = q4.absolute_failure_local | (q4.delta_cfr_db > 3.0)
safe_q4 = q4[(~q4.is_event) & (q4.delta_cfr_db <= 0.5)
             & (~q4.absolute_failure_local)]
tau_c_q4 = {f"q{c:g}": float(np.quantile(safe_q4.monitor_residual, c))
            for c in QUANTS}
rows = []
for qn, tm in tau_c_q4.items():
    for ts in [0.25, 0.5, 0.75, 1.0, 1.5]:
        esc = ((q4.monitor_residual > tm) | (q4.scout_score > ts)
               | ~np.isfinite(q4.monitor_residual))
        acc = ~esc
        n_unsafe = int(same_unsafe_q4.sum())
        far = float((same_unsafe_q4 & acc).sum()) / n_unsafe
        ev = q4.is_event
        rec_all = float((ev & esc).sum()) / int(ev.sum())
        ev_resc = ev & (q4.kind != "death")
        rec_resc = float((ev_resc & esc).sum()) / int(ev_resc.sum())
        med = float(q4.loc[acc, "delta_cfr_db"].median())
        ratio = float(np.where(acc, q4.local_candidate_ratio, 1.0).mean())
        rows.append(dict(q=qn, tau_m=round(tm, 4), tau_s=ts,
                         FAR=round(far, 4), rec_all=round(rec_all, 3),
                         rec_no_death=round(rec_resc, 3),
                         med=round(med, 3), cand=round(ratio, 3)))
g = pd.DataFrame(rows).drop_duplicates(subset=["q", "FAR", "rec_all"])
print(g.to_string(index=False))
print("\nq4 不可 escalate 捕获的 unsafe(monitor-only 视角)明细:")
for qn in ["q0.95"]:
    tm = tau_c_q4[qn]
    esc = (q4.monitor_residual > tm) | ~np.isfinite(q4.monitor_residual)
    quiet = q4[same_unsafe_q4 & ~esc]
    print(f"tau={qn}: unsafe 总数 {int(same_unsafe_q4.sum())},"
          f"monitor 漏 {len(quiet)}(其中 boundary_hit=True "
          f"{int(quiet.boundary_hit.sum())})")
    print(quiet[["kind", "frame", "is_event", "monitor_residual",
                 "boundary_hit", "delta_cfr_db", "nmse_local_db"]]
          .to_string(index=False))

print()
print("=" * 70)
print("③ q8 组合口径变体可行域(death 剔除召回)")
print("=" * 70)
safe_anchor = pair[(~pair.is_event) & (anch <= 0.5)
                   & (~pair.absolute_failure_local)]
tau_c = {f"q{c:g}": float(np.quantile(safe_anchor.monitor_residual, c))
         for c in QUANTS}
variants = {
    "A: unsafe=abs|anchΔ>3, recall 全事件": (unsafe_anchor, None),
    "B: unsafe=abs|anchΔ>3, recall 剔 death": (unsafe_anchor, "no_death"),
    "C: unsafe=仅绝对失败,   recall 剔 death": (pair.absolute_failure_local,
                                                "no_death"),
}
for name, (unsafe, rec_mode) in variants.items():
    print(f"\n--- {name} ---")
    feas = 0
    for qn, tm in tau_c.items():
        esc = ((pair.monitor_residual > tm) | pair.boundary_hit
               | ~np.isfinite(pair.monitor_residual))
        acc = ~esc
        n_u = int(unsafe.sum())
        far = float((unsafe & acc).sum()) / n_u if n_u else 0.0
        ev = pair.is_event if rec_mode is None else (
            pair.is_event & (pair.kind != "death"))
        rec = float((ev & esc).sum()) / int(ev.sum())
        med = float(anch[acc].median())
        ok = far <= .02 and rec >= .80 and med <= .5
        feas += ok
        print(f"  {qn}: FAR={far:.4f} recall={rec:.3f} "
              f"medΔanch={med:.3f} feasible={ok}")
    print(f"  可行 tau_monitor 档数:{feas}/6")

print()
print("=" * 70)
print("④ q8 v8 谓词(无 boundary)+ 锚定口径 + 剔 death(v7×v8 联合前瞻)")
print("=" * 70)
for qn, tm in tau_c.items():
    esc = ((pair.monitor_residual > tm)
           | ~np.isfinite(pair.monitor_residual))
    acc = ~esc
    n_u = int(unsafe_anchor.sum())
    far = float((unsafe_anchor & acc).sum()) / n_u
    ev = pair.is_event & (pair.kind != "death")
    rec = float((ev & esc).sum()) / int(ev.sum())
    print(f"  {qn}: FAR={far:.4f} recall(剔death)={rec:.3f}")
