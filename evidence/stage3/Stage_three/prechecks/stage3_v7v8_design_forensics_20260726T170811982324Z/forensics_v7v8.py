# -*- coding: utf-8 -*-
"""v7/v8 设计取证:只读既有 CSV,不跑任何新实验、不判任何门。

Part 1  G=1632 锚定口径可行域(q8 探针 × q4 配对 full 作为固定参考锚的代理)
Part 2  事件召回按 kind 分解(q8 与 q4 标定网格,验证 death 假说)
Part 3  G=816 E1 测量 run 升级通道剖析(v8 设计依据)
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

ROOT = r"C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\Stage_Output\Stage_three"
Q8 = ROOT + r"\prechecks\stage3_g1632_tau_precision_20260726T154508553320Z\calibration_probe_frames.csv"
Q4 = ROOT + r"\prechecks\stage3_tau_calibration_20260726T132323687213Z\calibration_probe_frames.csv"
E1 = ROOT + r"\runs\e1_20260726T150658907076Z\e1_frame_results.csv"

MONITOR_QUANTILES = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99]
SCOUT_GRID = [0.25, 0.5, 0.75, 1.0, 1.5]

q8 = pd.read_csv(Q8)
q4 = pd.read_csv(Q4)
key = ["seed", "rho", "track", "frame"]
pair = q8.merge(q4[key + ["nmse_full_db", "nmse_local_db"]], on=key,
                suffixes=("", "_q4"))
assert len(pair) == len(q8), (len(pair), len(q8))

print("#" * 72)
print("Part 1  G=1632 锚定口径可行域(锚 = 同帧配对 q4-full,代理)")
print("#" * 72)
anchored_delta = pair.nmse_local_db - pair.nmse_full_db_q4
same_delta = pair.delta_cfr_db
unsafe_anchor = pair.absolute_failure_local | (anchored_delta > 3.0)
unsafe_same = pair.absolute_failure_local | (same_delta > 3.0)
print(f"探针帧 {len(pair)},事件帧 {int(pair.is_event.sum())}")
print(f"同规模口径 unsafe:{int(unsafe_same.sum())} "
      f"(非事件 {int((unsafe_same & ~pair.is_event).sum())})")
print(f"锚定口径   unsafe:{int(unsafe_anchor.sum())} "
      f"(非事件 {int((unsafe_anchor & ~pair.is_event).sum())})")
print(f"锚定Δ分布:p50={anchored_delta.median():.3f} "
      f"p90={anchored_delta.quantile(.9):.3f} "
      f"p99={anchored_delta.quantile(.99):.3f} max={anchored_delta.max():.3f}")

safe_anchor = pair[(~pair.is_event) & (anchored_delta <= 0.5)
                   & (~pair.absolute_failure_local)]
print(f"锚定 safe 集:{len(safe_anchor)} 帧")
tau_cands = {f"q{c:g}": float(np.quantile(safe_anchor.monitor_residual, c))
             for c in MONITOR_QUANTILES}
print("tau_monitor 候选:", {k: round(v, 4) for k, v in tau_cands.items()})

rows = []
for qn, tm in tau_cands.items():
    for ts in SCOUT_GRID:
        esc = ((pair.monitor_residual > tm) | (pair.scout_score > ts)
               | pair.boundary_hit | ~np.isfinite(pair.monitor_residual))
        acc = ~esc
        n_unsafe = int(unsafe_anchor.sum())
        far = float((unsafe_anchor & acc).sum()) / n_unsafe if n_unsafe else 0.0
        ev = pair.is_event
        rec = float((ev & esc).sum()) / int(ev.sum())
        med = float(anchored_delta[acc].median())
        ratio = float(np.where(acc, pair.local_candidate_ratio, 1.0).mean())
        rows.append(dict(q=qn, tau_m=round(tm, 4), tau_s=ts, FAR=round(far, 4),
                         recall=round(rec, 3), med_delta=round(med, 3),
                         cand=round(ratio, 3),
                         feasible=(far <= .02 and rec >= .80 and med <= .5)))
g = pd.DataFrame(rows)
print("\n锚定口径 6x5 网格:")
print(g.to_string(index=False))
print(f"\n可行点数:{int(g.feasible.sum())}/30")

print("\n-- 召回率约束单独看(全部事件 incl. death):")
for qn, tm in tau_cands.items():
    esc = ((pair.monitor_residual > tm) | pair.boundary_hit
           | ~np.isfinite(pair.monitor_residual))
    ev = pair.is_event
    print(f"  {qn}: recall={float((ev & esc).sum()) / int(ev.sum()):.3f}")

print("#" * 72)
print("Part 2  事件召回按 kind 分解")
print("#" * 72)
for name, df in (("q8/G=1632", pair), ("q4/G=816", q4)):
    ev = df[df.is_event]
    print(f"\n[{name}] 事件帧 {len(ev)}(kind 分布 "
          f"{ev.kind.value_counts().to_dict()})")
    for qn_show in ["q0.8", "q0.95"]:
        safe_ref = (df[(~df.is_event) & (df.delta_cfr_db <= 0.5)
                       & (~df.absolute_failure_local)]
                    if name.startswith("q4") else safe_anchor)
        tm = float(np.quantile(safe_ref.monitor_residual,
                               float(qn_show[1:])))
        esc_ev = ((ev.monitor_residual > tm) | ev.boundary_hit
                  | ~np.isfinite(ev.monitor_residual))
        by = ev.assign(esc=esc_ev).groupby("kind").esc.agg(["sum", "count"])
        det = {k: f"{int(r['sum'])}/{int(r['count'])}"
               for k, r in by.iterrows()}
        print(f"  tau={qn_show}({tm:.3f}) 升级/总数 by kind: {det}")
    ev_missed_cols = ["kind", "monitor_residual", "boundary_hit",
                      "delta_cfr_db", "nmse_local_db"]
    tm95 = float(np.quantile(
        (safe_anchor if name.startswith("q8") else
         df[(~df.is_event) & (df.delta_cfr_db <= 0.5)
            & (~df.absolute_failure_local)]).monitor_residual, 0.95))
    miss = ev[~((ev.monitor_residual > tm95) | ev.boundary_hit
                | ~np.isfinite(ev.monitor_residual))]
    if len(miss):
        print(f"  q0.95 漏检 {len(miss)} 帧明细:")
        print(miss[ev_missed_cols].to_string(index=False))

print()
print("#" * 72)
print("Part 3  G=816 E1(e1_...150658)升级通道剖析")
print("#" * 72)
e1 = pd.read_csv(E1)
rt = e1[e1.method == "RG-LG-SOMP"].copy().reset_index(drop=True)
print(f"RG-LG 帧数 {len(rt)};mode 分布 {rt['mode'].value_counts().to_dict()}")

# 状态失效链:上一帧 final_noise_consistent=False -> 本帧 force_full。
rt["track_id"] = (rt.seed.astype(str) + "/" + rt.rho.astype(str) + "/"
                  + rt.track.astype(str))
rt = rt.sort_values(["track_id", "frame"]).reset_index(drop=True)
rt["prev_fnc"] = rt.groupby("track_id").final_noise_consistent.shift(1)
rt["prev_mode"] = rt.groupby("track_id")["mode"].shift(1)
# R_force 链:连续 15 个非 full 后强制(frames_since_full>=15)
def frames_since_full(sub):
    out, since = [], None
    for m in sub["mode"]:
        out.append(since)
        since = 0 if m == "full" else (0 if since is None else since) + 1
    return out
rt["since_full_before"] = np.concatenate(
    [frames_since_full(s) for _, s in rt.groupby("track_id", sort=False)])

full_frames = rt[rt["mode"] == "full"]
state_invalid = full_frames[full_frames.prev_fnc == False]  # noqa: E712
first_frames = full_frames[full_frames.frame == 0]
rforce = full_frames[(full_frames.since_full_before.astype(float) >= 15)
                     & (full_frames.prev_fnc != False)  # noqa: E712
                     & (full_frames.frame != 0)]
esc_full = full_frames.drop(state_invalid.index.union(
    first_frames.index).union(rforce.index))
print(f"\nfull 帧分解(共 {len(full_frames)}):首帧 {len(first_frames)},"
      f"状态失效强制 {len(state_invalid)},R_force 周期 {len(rforce)},"
      f"升级后仍不安全→full {len(esc_full)}")

exp = rt[rt["mode"] == "expanded"]
esc = rt[rt["mode"].isin(["expanded"])].index.union(esc_full.index)
esc_rows = rt.loc[esc]
b_only = esc_rows[esc_rows.boundary_hit & ~esc_rows.scout_hit
                  & (esc_rows.monitor_residual <= 1.324716)]
m_trig = esc_rows[esc_rows.monitor_residual > 1.324716]
print(f"升级帧(expanded+升级 full)共 {len(esc_rows)}:"
      f"boundary-only {len(b_only)},monitor>tau {len(m_trig)},"
      f"scout {int(esc_rows.scout_hit.sum())}")
print("注意:expanded 帧的 monitor_residual 列是扩张后复测值,"
      "boundary-only 判定按扩张后 r<=tau 的保守近似")

print("\nboundary-only 升级帧的结果画像(它们真的危险吗?):")
print(f"  Δ_vs_full: p50={b_only.delta_vs_full_db.median():.3f} "
      f"p90={b_only.delta_vs_full_db.quantile(.9):.3f} "
      f"max={b_only.delta_vs_full_db.max():.3f}")
print(f"  绝对失败数:{int(b_only.absolute_failure.sum())}")
print(f"  事件帧占比:{float(b_only.is_event.mean()):.3f}")

fnc_bad = rt[rt.final_noise_consistent == False]  # noqa: E712
print(f"\nfinal_noise_consistent=False 帧:{len(fnc_bad)}"
      f"(占 {len(fnc_bad)/len(rt):.1%})")
print(f"  这些帧自身 Δ_vs_full p50={fnc_bad.delta_vs_full_db.median():.3f} "
      f"p90={fnc_bad.delta_vs_full_db.quantile(.9):.3f}")
print(f"  绝对失败数:{int(fnc_bad.absolute_failure.sum())};"
      f"事件帧数:{int(fnc_bad.is_event.sum())}")
print(f"  mode 分布:{fnc_bad['mode'].value_counts().to_dict()}")
print(f"  紧随其后的强制 full 帧数(prev_fnc=False):{len(state_invalid)}")

# Full-SOMP 帧的对照:Full 的 refit 残差一致性没有单列,但 Full 与 RG-LG
# 共享 refit;用 Full 行的 stop_reason 观察噪声地板行为
fu = e1[e1.method == "Full-SOMP"]
print(f"\n[对照] Full-SOMP stop_reason:{fu.stop_reason.value_counts().to_dict()}"
      if "stop_reason" in fu.columns and fu.stop_reason.notna().any()
      else "\n[对照] Full-SOMP 行无 stop_reason 列(仅 RG-LG 落盘)")
print(f"RG-LG stop_reason:{rt.stop_reason.value_counts().to_dict()}")
print(f"RG-LG iterations 分布:{rt.iterations.value_counts().sort_index().to_dict()}")

# 事件帧升级通道(gate5 相关)
ev = rt[rt.is_event]
print(f"\n事件帧 {len(ev)}(kind {ev.kind.value_counts().to_dict()}):"
      f"升级 {int((ev['mode'] != 'local').sum())}/{len(ev)}")
print(ev.groupby("kind")["mode"].value_counts().to_string())
