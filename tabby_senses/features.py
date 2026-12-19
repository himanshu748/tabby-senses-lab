"""Turn the last half second of sensor history into one table row per joint.

Each control tick the detector sees one row per (arm, joint). All rows of all
arms go into a single ``predict`` call (the duckpfn trick: one call per tick).
"""

from __future__ import annotations

import numpy as np

FEATURES = (
    "joint",            # which joint (0-5), categorical
    "res_short",        # mean(primary - backup), last 0.1 s
    "res_long",         # mean(primary - backup), last 0.5 s
    "res_std_short",    # std of the residual, last 0.1 s
    "res_slope",        # residual slope over 0.5 s (rad/s)
    "tau_short",        # mean commanded torque / joint limit, last 0.1 s
    "tau_long",         # same over 0.5 s
    "p_std_short",      # std of primary reading, last 0.1 s
    "p_jump",           # largest step between two primary samples, last 0.1 s
    "vel_primary",      # primary velocity over last 0.1 s (rad/s)
    "vel_backup",       # backup velocity over last 0.1 s (rad/s)
    "vel_plan",         # planned joint velocity (rad/s)
    "track_err",        # plan minus primary, what the controller is chasing
    "track_err_backup", # plan minus backup
)
JOINT_COL = 0
SHORT = 50  # steps (0.1 s at 2 ms)
LONG = 250  # steps (0.5 s)


def joint_rows(
    primary: np.ndarray,   # (LONG, 6) newest last
    backup: np.ndarray,    # (LONG, 6)
    tau_norm: np.ndarray,  # (LONG, 6) torque / limit
    plan: np.ndarray,      # (LONG, 6) planned joint angles
    dt: float,
) -> np.ndarray:
    """Return a (6, len(FEATURES)) float array for one arm."""
    res = primary - backup
    s = slice(-SHORT, None)
    n_long = res.shape[0]
    tt = np.arange(n_long) * dt
    tt = tt - tt.mean()
    slope = (tt[:, None] * (res - res.mean(axis=0))).sum(axis=0) / (tt**2).sum()
    span = (SHORT - 1) * dt
    rows = np.column_stack(
        [
            np.arange(6, dtype=float),
            res[s].mean(axis=0),
            res.mean(axis=0),
            res[s].std(axis=0),
            slope,
            tau_norm[s].mean(axis=0),
            tau_norm.mean(axis=0),
            primary[s].std(axis=0),
            np.abs(np.diff(primary[s], axis=0)).max(axis=0),
            (primary[-1] - primary[-SHORT]) / span,
            (backup[-1] - backup[-SHORT]) / span,
            (plan[-1] - plan[-SHORT]) / span,
            plan[-1] - primary[s].mean(axis=0),
            plan[-1] - backup[s].mean(axis=0),
        ]
    )
    return rows
