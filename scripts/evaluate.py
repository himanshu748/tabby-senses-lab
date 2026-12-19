"""Closed-loop test: arms with faulty encoders, a detector in the loop, placement error out.

Modes:
  primary   trust the primary encoders (no detector)
  backup    always run on the backup encoders
  oracle    switch the faulty joint the instant its fault starts
  threshold | lightgbm | tabpfn | tabpfn-local   detector in the loop
  replay    re-run with TabPFN probabilities recorded earlier (no API calls)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tabby_senses.detectors import (
    LightGBMDetector,
    Replay,
    ResidualThreshold,
    TabPFNAPIDetector,
    TabPFNLocalDetector,
    context_sample,
)
from tabby_senses.metrics import episode_table, summary
from tabby_senses.sim import make_episodes, run, tick_times

FIXED_MODES = ("primary", "backup", "oracle")
EPISODE_S = 12.8


def quote(context_rows: int, cols: int, n_test: int, ticks: int) -> dict:
    """Ask the API what the run will cost, without uploading any data."""
    import tabpfn_client

    import os

    tabpfn_client.set_access_token(os.environ["TABPFN_TOKEN"])
    Xc = np.zeros((context_rows, cols))
    Xt = np.zeros((n_test, cols))
    fit = tabpfn_client.estimate_cost(Xc, Xt, operation="predict")
    cached = tabpfn_client.estimate_cost(Xc, Xt, operation="cache_predict")
    out = {
        "predict_per_tick": int(fit.estimated_cost),
        "cache_predict_per_tick": int(cached.estimated_cost),
        "ticks": ticks,
        "pricing_version": getattr(fit, "pricing_version", None),
    }
    out["total_without_cache"] = out["predict_per_tick"] * ticks
    out["total_with_cache"] = out["predict_per_tick"] + out["cache_predict_per_tick"] * ticks
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode")
    ap.add_argument("--train", type=Path, default=Path("data/train_rows.npz"))
    ap.add_argument("--context", type=int, default=1024, help="context rows given to the detector")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--scenario", default="mixed", choices=["mixed", "creep"])
    ap.add_argument("--tick-steps", type=int, default=50)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--replay-from", type=Path, help="binary decision rows from a recorded run")
    ap.add_argument("--estimate-only", action="store_true", help="print the token quote and stop")
    ap.add_argument("--max-estimated-tokens", type=int, default=None,
                    help="refuse to run if the quote is above this")
    args = ap.parse_args()

    eps = make_episodes(args.episodes, seed=args.seed, scenario=args.scenario)
    ticks = len(tick_times(EPISODE_S, args.tick_steps))
    name = args.mode + (f"-{args.tag}" if args.tag else "")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    record = {"mode": args.mode, "tag": args.tag, "scenario": args.scenario, "episodes": args.episodes, "seed": args.seed,
              "tick_steps": args.tick_steps, "confirm": args.confirm}

    detector = None
    if args.mode not in FIXED_MODES:
        d = np.load(args.train)
        Xc, yc = context_sample(d["X"], d["y"], args.context, seed=args.seed)
        record.update(context=int(len(yc)), context_faulty=int(yc.sum()))
        if args.mode == "threshold":
            detector = ResidualThreshold().fit(Xc, yc)
            record["thresholds"] = {"res_long": float(detector.t_res), "p_jump": float(detector.t_jump)}
        elif args.mode == "lightgbm":
            detector = LightGBMDetector(seed=args.seed).fit(Xc, yc)
        elif args.mode == "tabpfn":
            q = quote(len(yc), Xc.shape[1], args.episodes * 6, ticks)
            record["quote"] = q
            print("quote:", json.dumps(q))
            if args.estimate_only:
                return
            if args.max_estimated_tokens is not None and q["total_with_cache"] > args.max_estimated_tokens:
                raise SystemExit(f"quote {q['total_with_cache']} is above the cap {args.max_estimated_tokens}")
            detector = TabPFNAPIDetector(usage_path=args.out_dir / "usage_log.jsonl")
            detector.fit(Xc, yc)
        elif args.mode == "tabpfn-local":
            detector = TabPFNLocalDetector().fit(Xc, yc)
        elif args.mode == "replay":
            if args.replay_from is None:
                raise SystemExit("--replay-from is needed")
            detector = Replay([np.array([int(c) for c in line.strip()]) for line in args.replay_from.read_text().splitlines()])
        else:
            raise SystemExit(f"unknown mode {args.mode}")

    t0 = time.time()
    res = run(eps, mode="detector" if detector is not None else args.mode, detector=detector,
              tick_steps=args.tick_steps, confirm=args.confirm, log_rows=detector is not None)
    res.mode = name
    record["seconds"] = round(time.time() - t0, 1)
    record["summary"] = summary(eps, res)
    record["episodes_detail"] = episode_table(eps, res)
    if detector is not None and res.probs:
        np.savez_compressed(args.out_dir / f"probs_{name}.npz", probs=np.array(res.probs),
                            labels=np.array(res.labels))
    if isinstance(detector, TabPFNAPIDetector):
        record["api"] = {"predict_calls": detector.usage.calls, "rows": detector.usage.rows,
                         "seconds": round(detector.usage.seconds, 1),
                         "mean_call_s": round(detector.usage.seconds / max(detector.usage.calls, 1), 3)}
    (args.out_dir / f"closed_loop_{name}.json").write_text(json.dumps(record, indent=2))
    s = record["summary"]
    print(f"{name}: mean {s['mean_err_mm']} mm, fine {s['fine_pct']}%, slot {s['slot_pct']}%, "
          f"crashes {s['crash_count']}, caught {s['faults_caught']}/{s['faults']}, "
          f"median delay {s['median_delay_s']} s, false switches {s['false_switches_total']}")


if __name__ == "__main__":
    main()
