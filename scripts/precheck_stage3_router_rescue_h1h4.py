"""Router rescue demo + dynamic H1/H4 precheck (03 §29 item 5).

Block A - rescue: bit-identical regeneration of the five Fixed-RD
counterexample tracks; RG-LG-SOMP (calibrated taus) must recover the jumped
path that Fixed-RD permanently loses.

Block B - H1/H4 dynamics: fresh pre-registered seeds [307,311,313,317,331],
E1-style event mix (drift/jump/death/multi = 4/2/1/1 tracks per seed-rho,
16 frames each).  Per frame the router, Fixed-RD, and Full-SOMP run on
identical observations.  Reported against the frozen targets:

* H1: mean candidate-atom ratio <= 0.35;
* H4: relative disaster rate P(ΔCFR>3 dB vs Full) <= 2%, structural-event
  escalation recall >= 80%, and RG-LG disaster < Fixed-RD disaster.

This is a precheck, not the formal 1000-frame E1.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from rglg.estimators import (  # noqa: E402
    PrecomputedDictionary,
    least_squares,
    scatter_to_full,
    somp,
    somp_precomputed,
)
from rglg.estimators.reduced_dictionary import local_neighborhood  # noqa: E402
from rglg.estimators.router import (  # noqa: E402
    RouterConfig,
    RouterState,
    rg_lg_somp,
)
from rglg.metrics import match_delays_one_to_one, nmse_db  # noqa: E402
from rglg.signal.dictionary import (  # noqa: E402
    build_delay_dictionary,
    delay_grid,
    restore_physical_coefficients,
)
from rglg.signal.pilots import (  # noqa: E402
    make_active_indices,
    make_pilot_indices,
    split_fit_monitor_positions,
)
from rglg.signal.synthetic import (  # noqa: E402
    add_scaled_noise,
    ar1_gains,
    complex_normal,
    jitter_delays,
    qpsk_symbols,
    sample_offgrid_delays,
)

SCHEMA_VERSION = "stage3_router_rescue_h1h4_v1"
SNR_DB = 15.0
K_BASE = 4
MIN_SEP = 4.0
MIN_JUMP = 10.0
RESCUE_FRAMES = 32
RESCUE_JUMP_FRAME = 16
RESCUE_JUMP_PATH = 1
H1H4_SEEDS = [307, 311, 313, 317, 331]
H1H4_FRAMES = 16
H1H4_EVENT_FRAME = 8
H1H4_TRACK_MIX = ["drift"] * 4 + ["jump"] * 2 + ["death"] + ["multi"]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> int:
    config = yaml.safe_load(
        (REPO_ROOT / "configs" / "mvp.yaml").read_text("utf-8"))
    ofdm, dic, prop, somp_cfg = (
        config["ofdm"], config["dictionary"], config["proposed"],
        config["somp"])
    nfft = int(ofdm["nfft"])
    n_active = int(ofdm["active_subcarriers"])
    T = int(ofdm["temporal_blocks"])
    ratio = float(ofdm["pilot_ratios"][0])
    length = int(dic["effective_cir_length"])
    q = int(dic["fractional_oversampling"])
    G = q * length
    radius = int(prop["local_radius"])
    seeds = [int(x) for x in config["seed_list"]]
    controls = {
        "kmax": int(somp_cfg["kmax"]),
        "residual_stop": somp_cfg["residual_stop"],
        "noise_residual_multiplier": float(
            somp_cfg["noise_residual_multiplier"]),
        "min_relative_improvement": float(
            somp_cfg["min_relative_improvement"]),
        "max_condition_number": float(somp_cfg["max_condition_number"]),
    }
    router_config = RouterConfig(
        radius=radius,
        expanded_radius=int(prop["expanded_radius"]),
        scout_stride=int(prop["scout_stride"]),
        scout_offset=int(prop["scout_offset"]),
        force_full_period=int(prop["force_full_period"]),
        tau_monitor=float(prop["tau_monitor"]),
        tau_scout=float(prop["tau_scout"]),
        somp_controls=controls,
    )

    output_root = REPO_ROOT.parent / "Stage_Output" / "Stage_three" / "prechecks"
    run_id = f"stage3_router_rescue_h1h4_{utc_stamp()}"
    out = output_root / run_id
    out.mkdir(parents=True, exist_ok=False)

    active = make_active_indices(nfft, n_active)
    symbols_all = qpsk_symbols(np.random.default_rng(seeds[0]), n_active)
    pilot_bins = make_pilot_indices(active, ratio, kind=ofdm["pilot_pattern"])
    pos_map = {int(b): i for i, b in enumerate(active)}
    positions = np.asarray([pos_map[int(b)] for b in pilot_bins])
    pilot_symbols = symbols_all[positions]
    fine = delay_grid(length, q)
    A_all, _, scales = build_delay_dictionary(
        pilot_bins, nfft, fine, pilot_symbols=pilot_symbols,
        normalize_columns=True)
    precomputed = PrecomputedDictionary.from_matrix(A_all)
    F_act, _, _ = build_delay_dictionary(
        active, nfft, fine, pilot_symbols=np.ones(active.size, dtype=complex),
        normalize_columns=False)
    fit_pos, mon_pos = split_fit_monitor_positions(
        pilot_bins.size, float(ofdm["monitor_fraction_of_pilots"]))
    A_fit, A_mon = A_all[fit_pos, :], A_all[mon_pos, :]
    hard_tol = 1.0 / (2.0 * q)
    diag_tol = 1.0 / q

    def refit_cfr(support: np.ndarray, Y_all: np.ndarray) -> np.ndarray:
        coef = least_squares(A_all[:, support], Y_all)
        phys = restore_physical_coefficients(coef, scales[support])
        return F_act @ scatter_to_full(phys, support, G)

    def observe(delays: np.ndarray, gains: np.ndarray, nz) -> tuple:
        Fa, _, _ = build_delay_dictionary(
            active, nfft, delays,
            pilot_symbols=np.ones(active.size, dtype=complex),
            normalize_columns=False)
        truth = Fa @ gains
        std_noise = complex_normal(nz, (active.size, T))
        _, nscale = add_scaled_noise(truth, std_noise, SNR_DB)
        nv = float(nscale**2 * np.mean(np.abs(std_noise) ** 2))
        Ap, _, _ = build_delay_dictionary(
            pilot_bins, nfft, delays, pilot_symbols=pilot_symbols,
            normalize_columns=False)
        Y_all = Ap @ gains + nscale * std_noise[positions, :]
        return truth, Y_all, nv

    def advance_gains(gains, rho, ch):
        K_now = gains.shape[0]
        innov = np.sqrt(1 - rho**2) / np.sqrt(K_now)
        last = gains[:, -1]
        new = np.empty((K_now, T), dtype=np.complex128)
        cur = rho * last + innov * complex_normal(ch, K_now)
        new[:, 0] = cur
        for b in range(1, T):
            cur = rho * cur + innov * complex_normal(ch, K_now)
            new[:, b] = cur
        return new

    rows: list[dict] = []

    def run_methods(track_tag, seed, kind, frame, delays, truth, Y_all, nv,
                    rd_support, router_state, is_event):
        nc = {**controls, "noise_variance": nv}
        Y_fit, Y_mon = Y_all[fit_pos, :], Y_all[mon_pos, :]

        full = somp_precomputed(Y_all, precomputed, **nc)
        full_cfr = refit_cfr(full.support, Y_all)
        nmse_full = nmse_db(full_cfr, truth)

        if rd_support is None:
            rd_result = full
            rd_candidate = G
        else:
            cand = local_neighborhood(rd_support, radius, G)
            rd_result = somp(Y_all, A_all, candidate=cand, **nc)
            rd_candidate = int(cand.size)
        rd_cfr = refit_cfr(rd_result.support, Y_all)
        nmse_rd = nmse_db(rd_cfr, truth)

        h_router, router_state, audit = rg_lg_somp(
            Y_fit, Y_mon, Y_all, A_fit, A_mon, A_all, scales,
            router_state, router_config, nv)
        router_cfr = F_act @ h_router
        nmse_router = nmse_db(router_cfr, truth)

        for method, nm, sup, cand_size, extra in (
            ("Full-SOMP", nmse_full, full.support, G, {}),
            ("Fixed-RD-SOMP", nmse_rd, rd_result.support, rd_candidate, {}),
            ("RG-LG-SOMP", nmse_router, audit["support"],
             audit["candidate_size"],
             {"mode": audit["mode"], "escalated": audit["mode"] != "local",
              "monitor_residual": audit["monitor_residual"],
              "expanded": audit["expanded"]}),
        ):
            est = sup / q
            rows.append({
                "block": track_tag, "seed": seed, "kind": kind,
                "frame": frame, "method": method, "nmse_db": nm,
                "delta_vs_full_db": nm - nmse_full,
                "candidate_ratio": cand_size / G,
                "recall_hard": match_delays_one_to_one(
                    est, delays, hard_tol)["recall"],
                "recall_diag": match_delays_one_to_one(
                    est, delays, diag_tol)["recall"],
                "is_event": is_event,
                **{k: extra.get(k) for k in
                   ("mode", "escalated", "monitor_residual", "expanded")},
            })
        return rd_result.support, router_state

    # ---- Block A: rescue on the exact counterexample tracks -----------------
    for seed in seeds:
        ch = np.random.default_rng(np.random.SeedSequence([seed, 0]))
        nz = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        delays = sample_offgrid_delays(ch, float(length), K_BASE, MIN_SEP)
        gains = ar1_gains(ch, K_BASE, T, 0.95)
        rd_support = None
        router_state = RouterState()
        for frame in range(RESCUE_FRAMES):
            if frame > 0:
                delays = jitter_delays(ch, delays, q, float(length))
                gains = advance_gains(gains, 0.95, ch)
            if frame == RESCUE_JUMP_FRAME:
                others = np.delete(delays, RESCUE_JUMP_PATH)
                old = float(delays[RESCUE_JUMP_PATH])
                for _ in range(1000):
                    cand = float(ch.uniform(0.0, float(length)))
                    if (np.all(np.abs(others - cand) >= MIN_SEP)
                            and abs(cand - old) >= MIN_JUMP):
                        break
                delays = delays.copy()
                delays[RESCUE_JUMP_PATH] = cand
            truth, Y_all, nv = observe(delays, gains, nz)
            rd_support, router_state = run_methods(
                "rescue", seed, "jump", frame, delays, truth, Y_all, nv,
                rd_support, router_state, frame == RESCUE_JUMP_FRAME)

    # ---- Block B: H1/H4 dynamic event mix ----------------------------------
    rhos = [float(x) for x in config["synthetic"]["rho_gain"]]
    for seed in H1H4_SEEDS:
        for rho_i, rho in enumerate(rhos):
            for track_i, kind in enumerate(H1H4_TRACK_MIX):
                ch = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 0]))
                nz = np.random.default_rng(
                    np.random.SeedSequence([seed, rho_i, track_i, 1]))
                delays = sample_offgrid_delays(
                    ch, float(length), K_BASE, MIN_SEP)
                gains = ar1_gains(ch, K_BASE, T, rho)
                rd_support = None
                router_state = RouterState()
                for frame in range(H1H4_FRAMES):
                    if frame > 0:
                        delays = jitter_delays(ch, delays, q, float(length))
                        gains = advance_gains(gains, rho, ch)
                    is_event = frame == H1H4_EVENT_FRAME and kind != "drift"
                    if is_event:
                        if kind in ("jump", "multi"):
                            for j in range(2 if kind == "multi" else 1):
                                others = np.delete(delays, j)
                                old = float(delays[j])
                                for _ in range(1000):
                                    cand = float(ch.uniform(0, length))
                                    if (np.all(np.abs(others - cand)
                                               >= MIN_SEP)
                                            and abs(cand - old) >= MIN_JUMP):
                                        break
                                delays = delays.copy()
                                delays[j] = cand
                        elif kind == "death":
                            delays = np.delete(delays, 0)
                            gains = np.delete(gains, 0, axis=0)
                    truth, Y_all, nv = observe(delays, gains, nz)
                    rd_support, router_state = run_methods(
                        "h1h4", seed, kind, frame, delays, truth, Y_all, nv,
                        rd_support, router_state, is_event)

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "router_frame_results.csv", index=False)

    # ---- verdicts -----------------------------------------------------------
    h1h4 = raw[raw.block == "h1h4"]
    router = h1h4[h1h4.method == "RG-LG-SOMP"]
    rd = h1h4[h1h4.method == "Fixed-RD-SOMP"]
    h1_ratio = float(router.candidate_ratio.mean())
    disaster_router = float((router.delta_vs_full_db > 3.0).mean())
    disaster_rd = float((rd.delta_vs_full_db > 3.0).mean())
    events = router[router.is_event.astype(bool)]
    event_recall = float(events.escalated.astype(bool).mean())

    rescue = raw[raw.block == "rescue"]
    after = rescue[rescue.frame >= RESCUE_JUMP_FRAME]
    med_after = {
        m: float(after[after.method == m].nmse_db.median())
        for m in ("Full-SOMP", "Fixed-RD-SOMP", "RG-LG-SOMP")
    }
    router_after = after[after.method == "RG-LG-SOMP"]
    rescue_recall_after = float(router_after.recall_diag.mean())
    event_frames = rescue[
        (rescue.method == "RG-LG-SOMP") & (rescue.frame == RESCUE_JUMP_FRAME)]
    rescue_escalated = int(event_frames.escalated.astype(bool).sum())

    summary = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tau": {"tau_monitor": router_config.tau_monitor,
                "tau_scout": router_config.tau_scout},
        "rescue": {
            "tracks": len(seeds),
            "escalated_at_jump_frame": rescue_escalated,
            "router_recall_diag_after_jump": rescue_recall_after,
            "median_nmse_after_jump_db": med_after,
        },
        "h1h4": {
            "seeds": H1H4_SEEDS, "track_mix": H1H4_TRACK_MIX,
            "frames": int(len(router)),
            "event_frames": int(events.shape[0]),
            "H1_mean_candidate_ratio": h1_ratio,
            "H1_target": 0.35,
            "H1_pass_precheck": bool(h1_ratio <= 0.35),
            "H4_relative_disaster_rate": disaster_router,
            "H4_disaster_target": 0.02,
            "H4_pass_precheck": bool(disaster_router <= 0.02),
            "H4_event_escalation_recall": event_recall,
            "H4_recall_target": 0.80,
            "H4_recall_pass_precheck": bool(event_recall >= 0.80),
            "fixed_rd_relative_disaster_rate": disaster_rd,
            "router_disaster_below_fixed_rd": bool(
                disaster_router < disaster_rd),
            "router_mode_counts": router["mode"].value_counts().to_dict(),
        },
        "notes": [
            "Precheck volumes, not the formal 1000-frame E1 statistics.",
            "Rescue tracks regenerate the Fixed-RD counterexample streams "
            "bit-identically (same SeedSequence layout).",
        ],
    }
    (out / "router_summary.json").write_text(
        json.dumps(summary, indent=2), "utf-8")

    # ---- figure -------------------------------------------------------------
    mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                       "DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), constrained_layout=True)
    colors = {"Full-SOMP": "#2D5FA8", "Fixed-RD-SOMP": "#B4540A",
              "RG-LG-SOMP": "#1B7F5C"}

    ax = axes[0]
    for method, color in colors.items():
        med = (rescue[rescue.method == method]
               .groupby("frame").nmse_db.median())
        ax.plot(med.index, med.to_numpy(), color=color, linewidth=2.4,
                label=method)
    ax.axvline(RESCUE_JUMP_FRAME, color="#555555", linestyle="--")
    ax.set_xlabel("帧序号")
    ax.set_ylabel("Active-band CFR NMSE (dB)")
    ax.set_title("救回验证:同一反例轨道(5 seeds 中位)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for method, color in colors.items():
        med = (rescue[rescue.method == method]
               .groupby("frame").recall_diag.mean())
        ax.plot(med.index, med.to_numpy(), color=color, linewidth=2.4,
                label=f"{method} recall@1/q")
    ax.axvline(RESCUE_JUMP_FRAME, color="#555555", linestyle="--")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("帧序号")
    ax.set_ylabel("支持召回(均值)")
    ax.set_title("救回验证:支持召回")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ratios = router.candidate_ratio.to_numpy()
    ax.hist(ratios, bins=30, color="#1B7F5C", alpha=0.8)
    ax.axvline(0.35, color="#B4540A", linestyle="--", linewidth=2,
               label="H1 目标 0.35")
    ax.axvline(h1_ratio, color="#1A2733", linewidth=2,
               label=f"均值 {h1_ratio:.3f}")
    ax.set_xlabel("候选原子比 G_used/G")
    ax.set_ylabel("帧数")
    ax.set_title(
        f"H1/H4 动态预检:候选比(灾难率 {disaster_router * 100:.1f}%, "
        f"事件召回 {event_recall * 100:.0f}%)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "RG-LG-SOMP 路由器预检 — tau_monitor="
        f"{router_config.tau_monitor:.3f}, tau_scout="
        f"{router_config.tau_scout:g}", fontsize=12.5)
    fig.savefig(out / "router_precheck.png", dpi=160)

    report = [
        "# RG-LG-SOMP 路由器救回验证与 H1/H4 动态预检",
        "",
        f"run_id: `{run_id}`  ",
        f"tau_monitor={router_config.tau_monitor:.4f}(标定 q0.99),"
        f"tau_scout={router_config.tau_scout:g}(标定网格)",
        "",
        "## A. 救回验证(与 Fixed-RD 反例逐位相同的 5 条轨道)",
        "",
        f"- 跳变帧升级触发:{rescue_escalated}/5 条轨道;",
        f"- 跳后 RG-LG recall@1/q 均值:{rescue_recall_after:.3f};",
        f"- 跳后中位 NMSE:Full {med_after['Full-SOMP']:.2f} dB / "
        f"RG-LG {med_after['RG-LG-SOMP']:.2f} dB / "
        f"Fixed-RD {med_after['Fixed-RD-SOMP']:.2f} dB。",
        "",
        "## B. H1/H4 动态预检(新种子,E1 事件混合)",
        "",
        f"- 帧数 {len(router)}(事件帧 {events.shape[0]});",
        f"- **H1** 平均候选比 {h1_ratio:.3f}(目标 ≤0.35):"
        f"{'通过' if h1_ratio <= 0.35 else '未达'}(预检口径);",
        f"- **H4** 相对灾难率 {disaster_router * 100:.2f}%(目标 ≤2%):"
        f"{'通过' if disaster_router <= 0.02 else '未达'};"
        f"事件升级召回 {event_recall * 100:.1f}%(目标 ≥80%):"
        f"{'通过' if event_recall >= 0.80 else '未达'};",
        f"- Fixed-RD 相对灾难率 {disaster_rd * 100:.2f}%,"
        f"RG-LG {'低于' if disaster_router < disaster_rd else '不低于'}"
        " Fixed-RD;",
        f"- 模式分布:{summary['h1h4']['router_mode_counts']}。",
        "",
        "预检结论仅用于放行正式 E1;H1-H4 的正式判定必须在 1000 帧 "
        "off-grid 主轨 E1 上按 03 §13.4 执行。",
    ]
    (out / "router_report.md").write_text("\n".join(report), "utf-8")

    print(f"[ROUTER-PRECHECK] run_id={run_id}")
    print(f"[ROUTER-PRECHECK] rescue: escalated {rescue_escalated}/5, "
          f"recall_after={rescue_recall_after:.3f}, "
          f"median NMSE after jump: full={med_after['Full-SOMP']:.2f} / "
          f"rglg={med_after['RG-LG-SOMP']:.2f} / "
          f"rd={med_after['Fixed-RD-SOMP']:.2f} dB")
    print(f"[ROUTER-PRECHECK] H1 ratio={h1_ratio:.3f} (<=0.35), "
          f"H4 disaster={disaster_router * 100:.2f}% (<=2%), "
          f"event recall={event_recall * 100:.1f}% (>=80%), "
          f"rd disaster={disaster_rd * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
