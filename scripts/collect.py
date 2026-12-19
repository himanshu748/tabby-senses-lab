"""Log labelled sensor rows from arms that trust their primary encoders.

These logs are Pine's "laptop full of sensor logs": each row is one joint at one
control tick, labelled 1 if that joint's primary encoder was faulty.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from tabby_senses.features import FEATURES
from tabby_senses.sim import make_episodes, run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--tick-steps", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("data/train_rows.npz"))
    args = ap.parse_args()

    t0 = time.time()
    eps = make_episodes(args.episodes, seed=args.seed)
    res = run(eps, mode="primary", tick_steps=args.tick_steps, log_rows=True)
    X = np.concatenate(res.rows)
    y = np.concatenate(res.labels)
    ticks = len(res.rows)
    episode_id = np.tile(np.repeat(np.arange(len(eps)), 6), ticks)
    kinds = np.array([e.fault.kind for e in eps])
    fault_kind = np.where(y == 1, kinds[episode_id], "none")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y, episode=episode_id, fault_kind=fault_kind,
                        features=np.array(FEATURES))
    meta = {
        "episodes": args.episodes,
        "seed": args.seed,
        "tick_steps": args.tick_steps,
        "rows": int(len(y)),
        "fault_rows": int(y.sum()),
        "faults": {k: int((kinds == k).sum()) for k in sorted(set(kinds))},
        "seconds": round(time.time() - t0, 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
