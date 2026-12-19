"""Score a closed-loop run: placement accuracy and how well faults were caught."""

from __future__ import annotations

import numpy as np

from .sim import Episode, RunResult

FINE_MM = 1.0   # parcel lands on its mark
SLOT_MM = 10.0  # parcel still fits its shelf slot
CRASH_MM = 50.0  # parcel misses the shelf slot badly


def episode_table(episodes: list[Episode], res: RunResult) -> list[dict]:
    rows = []
    for i, ep in enumerate(episodes):
        f = ep.fault
        err_mm = res.reach_err[i] * 1000
        after = res.hold_end_t > f.onset
        sw = res.switch_t[i]
        switched = np.flatnonzero(np.isfinite(sw))
        hit = f.kind != "none" and f.joint in switched
        wrong = [int(j) for j in switched if j != f.joint]
        rows.append(
            {
                "episode": i,
                "fault": f.kind,
                "joint": int(f.joint),
                "onset_s": None if not np.isfinite(f.onset) else round(float(f.onset), 3),
                "magnitude": round(float(f.magnitude), 5),
                "errors_mm": [round(float(e), 3) for e in err_mm],
                "mean_err_mm": round(float(err_mm.mean()), 3),
                "post_fault_mean_mm": (round(float(err_mm[after].mean()), 3) if after.any() else None),
                "caught": bool(hit),
                "delay_s": (round(float(sw[f.joint] - f.onset), 3) if hit else None),
                "false_switches": wrong,
            }
        )
    return rows


def summary(episodes: list[Episode], res: RunResult) -> dict:
    tab = episode_table(episodes, res)
    err = res.reach_err.flatten() * 1000
    faulty = [r for r in tab if r["fault"] != "none"]
    healthy = [r for r in tab if r["fault"] == "none"]
    delays = [r["delay_s"] for r in faulty if r["delay_s"] is not None]
    by_kind = {}
    for kind in sorted({r["fault"] for r in tab}):
        sel = [r for r in tab if r["fault"] == kind]
        e = np.concatenate([r["errors_mm"] for r in sel])
        by_kind[kind] = {
            "episodes": len(sel),
            "mean_err_mm": round(float(np.mean(e)), 3),
            "caught": sum(r["caught"] for r in sel),
        }
    return {
        "mode": res.mode,
        "episodes": len(tab),
        "placements": int(err.size),
        "mean_err_mm": round(float(err.mean()), 3),
        "median_err_mm": round(float(np.median(err)), 3),
        "p95_err_mm": round(float(np.quantile(err, 0.95)), 3),
        "fine_pct": round(100 * float(np.mean(err <= FINE_MM)), 2),
        "slot_pct": round(100 * float(np.mean(err <= SLOT_MM)), 2),
        "crash_count": int(np.sum(err > CRASH_MM)),
        "faults": len(faulty),
        "faults_caught": sum(r["caught"] for r in faulty),
        "median_delay_s": (round(float(np.median(delays)), 3) if delays else None),
        "healthy_arms": len(healthy),
        "healthy_arms_false_switch": sum(bool(r["false_switches"]) for r in healthy),
        "false_switches_total": sum(len(r["false_switches"]) for r in tab),
        "detector_calls": res.detector_calls,
        "by_fault": by_kind,
    }
