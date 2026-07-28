# -*- coding: utf-8 -*-
"""v7/v8 E1 报告级补算(审计缺口:CI、P 分位、连续失锁、事件恢复)。

只读两个正式 E1 run 的逐帧 CSV,不判门、不改任何冻结产物。
- 置信区间:层级 bootstrap(外层 seed、内层 track,2000 次,95% 百分位),
  依 03 §21.2 精神(算法无训练,seed 为最外层独立单元)。
- P50/P90/P95/P99 时延逐方法。
- 连续失锁长度:每方法每轨道 delta_same>3dB 的最大连续帧数(02 §4.5)。
- 事件恢复帧数:事件帧起至首个 delta_same<=0.5dB 帧的帧数(RG-LG,按 kind)。
明确不可由 CSV 补算(需按冻结种子重跑,留待裁决):线性域 global NMSE、
CIR NMSE、support precision。
"""
import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd

ROOT = r"C:\Users\shuaijie\OneDrive\桌面\channel_estimation_analysis\Stage_Output\Stage_three"
RUNS = {
    "v7_g1632": ROOT + r"\runs\e1_v7_g1632_20260726T171841142565Z",
    "v8_g816": ROOT + r"\runs\e1_v8_g816_20260726T172714675174Z",
}
OUT = sys.argv[1]
N_BOOT = 2000
rng = np.random.default_rng(20260727)

def gate_metrics(df):
    rt = df[df.method == "RG-LG-SOMP"]
    fu = df[df.method == "Full-SOMP"]
    rd = df[df.method == "Fixed-RD-SOMP"]
    out = {
        "gate1_mean_candidate_ratio": rt.candidate_ratio.mean(),
        "gate2_median_latency_ratio": (rt.latency_ns.median()
                                       / fu.latency_ns.median()),
        "gate3a_median_delta_same_db": rt.delta_same_db.median(),
        "gate4a_absolute_failure_rate": rt.absolute_failure.mean(),
        "gate4b_anchored_disaster_rate": rt.anchored_disaster.mean(),
        "gate6_fixed_rd_anchored_disaster_rate": rd.anchored_disaster.mean(),
    }
    if "delta_anchor_db" in rt.columns:
        out["gate3b_median_delta_anchor_db"] = rt.delta_anchor_db.median()
    return out

results = {}
for name, run_dir in RUNS.items():
    df = pd.read_csv(run_dir + r"\e1_frame_results.csv")
    df["track_id"] = (df.seed.astype(str) + "/" + df.rho.astype(str)
                      + "/" + df.track.astype(str))
    point = gate_metrics(df)

    # --- 层级 bootstrap:外层重采样 seed,内层重采样该 seed 的 track ---
    seeds = df.seed.unique()
    tracks_by_seed = {s: df[df.seed == s].track_id.unique() for s in seeds}
    frames_by_track = {t: sub for t, sub in df.groupby("track_id")}
    boot = {k: [] for k in point}
    for _ in range(N_BOOT):
        pick_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        parts = []
        for s in pick_seeds:
            tr = tracks_by_seed[s]
            pick_tracks = rng.choice(tr, size=len(tr), replace=True)
            parts.extend(frames_by_track[t] for t in pick_tracks)
        bs = pd.concat(parts, ignore_index=True)
        for k, v in gate_metrics(bs).items():
            boot[k].append(v)
    cis = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
           for k, v in boot.items()}

    # --- P 分位时延 ---
    lat = {}
    for m, sub in df.groupby("method"):
        q = sub.latency_ns.quantile([0.5, 0.9, 0.95, 0.99]) / 1e6
        lat[m] = {f"p{int(p*100)}_ms": round(float(val), 4)
                  for p, val in q.items()}
    fu_med = df[df.method == "Full-SOMP"].latency_ns.median()
    lat_ratio = {m: {k: round(v / (fu_med / 1e6), 4)
                     for k, v in d.items()} for m, d in lat.items()}

    # --- 连续失锁长度(delta_same>3dB 连续帧数)---
    def max_run(mask):
        best = cur = 0
        for v in mask:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best
    lock = {}
    for m, sub in df.groupby("method"):
        runs = [max_run((t.sort_values("frame").delta_same_db > 3.0)
                        .to_numpy())
                for _, t in sub.groupby("track_id")]
        lock[m] = {"max_consecutive_gt3db_frames": int(max(runs)),
                   "tracks_with_any_gt3db": int(sum(r > 0 for r in runs)),
                   "n_tracks": len(runs)}

    # --- 事件恢复帧数(RG-LG,delta_same<=0.5 为恢复)---
    rt = df[df.method == "RG-LG-SOMP"]
    rec = {}
    for kind in ("jump", "birth", "death", "multi"):
        vals = []
        for _, t in rt[rt.kind == kind].groupby("track_id"):
            t = t.sort_values("frame")
            ev = t[t.is_event.astype(bool)]
            if ev.empty:
                continue
            f0 = int(ev.frame.iloc[0])
            after = t[t.frame >= f0]
            ok = after[after.delta_same_db <= 0.5]
            vals.append(int(ok.frame.iloc[0]) - f0 if len(ok) else None)
        done = [v for v in vals if v is not None]
        rec[kind] = {"recovery_frames": sorted(done),
                     "unrecovered_tracks": int(sum(v is None for v in vals))}

    results[name] = {
        "run_dir": run_dir,
        "point_estimates": {k: round(float(v), 6)
                            for k, v in point.items()},
        "bootstrap_95ci": cis,
        "bootstrap_method": ("hierarchical: outer seed resample, inner "
                            "track resample, 2000 reps, percentile"),
        "latency_quantiles_ms": lat,
        "latency_quantiles_ratio_vs_full_median": lat_ratio,
        "consecutive_lockloss": lock,
        "rglg_event_recovery_frames_delta_le_0p5db": rec,
    }
    print(f"== {name} ==")
    for k, v in point.items():
        lo, hi = cis[k]
        print(f"  {k}: {v:.4f}  CI95=[{lo:.4f}, {hi:.4f}]")
    print("  RG-LG lat p50/p95/p99:",
          lat["RG-LG-SOMP"]["p50_ms"], lat["RG-LG-SOMP"]["p95_ms"],
          lat["RG-LG-SOMP"]["p99_ms"])
    print("  连续失锁 max(RG-LG/Fixed-RD):",
          lock["RG-LG-SOMP"]["max_consecutive_gt3db_frames"], "/",
          lock["Fixed-RD-SOMP"]["max_consecutive_gt3db_frames"])
    print("  恢复帧数:", {k: v["recovery_frames"] for k, v in rec.items()})

results["not_computable_from_csv"] = [
    "linear-domain global NMSE (needs error/truth energies; rerun required)",
    "CIR NMSE (delay-domain; rerun required)",
    "support precision (only recall_diag stored; rerun required)",
]
with open(OUT + r"\supplements.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("saved:", OUT + r"\supplements.json")
