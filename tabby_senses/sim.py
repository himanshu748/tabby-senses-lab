"""Run many workshop arms in lockstep, with a sensor-fault detector in the loop.

Every arm visits the same kind of job: 8 drop spots on the parcel shelf, moving
for 1.0 s and holding for 0.6 s at each. A PD controller with gravity
compensation closes the loop on the *measured* joint angles. Every
``tick_steps`` physics steps, one detector call scores every (arm, joint) row;
a joint whose primary encoder is flagged on ``confirm`` ticks in a row is
switched to its backup encoder for the rest of the run.

Physics time and wall time are decoupled: while the detector thinks, the
simulation waits. Latency of a real deployment is discussed in the README.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import mujoco
import numpy as np

from .features import FEATURES, LONG, joint_rows
from .ik import parcel_targets, solve_ik
from .scene import HOME, MAX_TARGETS, N_JOINTS, load_model, parcel_points, tool_site_id, torque_limits
from .sensors import Fault, JointSensors, sample_fault

KP = np.array([1500.0, 1500.0, 1000.0, 200.0, 200.0, 150.0])
KD = np.array([120.0, 120.0, 80.0, 12.0, 12.0, 8.0])
VEL_ALPHA = 0.2  # low-pass on finite-difference velocity
MOVE_S = 1.0
HOLD_S = 0.6
MEASURE_S = 0.1  # reach error = mean tool error over the last 0.1 s of each hold

# Drop spots: 4 lanes x 2 shelf boards, a little above the board, tool pointing down.
SHELF_SPOTS = np.array(
    [[0.6, y, z] for z in (0.18, 0.38) for y in (-0.33, -0.11, 0.11, 0.33)]
)


class Detector(Protocol):
    name: str

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - protocol
        ...


@dataclass
class Episode:
    seed: int
    fault: Fault
    spots: np.ndarray  # (n_targets, 3)


SCENARIOS = {
    "mixed": {},
    # Slow creep: a coupling working loose. Hard to tell from gearbox backlash at first.
    "creep": {"kinds": ("drift",), "drift_range": (0.001, 0.006), "healthy_prob": 0.2},
}


def make_episodes(n: int, seed: int, healthy_prob: float = 0.25, n_targets: int = 8,
                  scenario: str = "mixed") -> list[Episode]:
    rng = np.random.default_rng(seed)
    kw = dict(SCENARIOS[scenario])
    healthy_prob = kw.pop("healthy_prob", healthy_prob)
    out = []
    for i in range(n):
        order = rng.permutation(len(SHELF_SPOTS))[:n_targets]
        spots = SHELF_SPOTS[order] + rng.uniform(-0.03, 0.03, size=(n_targets, 3)) * np.array([0.5, 1, 0.5])
        out.append(Episode(seed=int(rng.integers(1 << 31)), fault=sample_fault(rng, healthy_prob, **kw), spots=spots))
    return out


READY_POS = np.array([0.42, 0.0, 0.45])
_READY_CACHE: dict = {}


def ready_pose(model: mujoco.MjModel) -> np.ndarray:
    """Start pose: tool above the bench, facing the shelf (+x)."""
    if "q" not in _READY_CACHE:
        seed = HOME.copy()
        seed[0] = -np.pi
        q, err = solve_ik(model, READY_POS, q_init=seed, iters=600)
        if err > 1e-4:
            raise RuntimeError("ready pose IK failed")
        _READY_CACHE["q"] = q
    return _READY_CACHE["q"].copy()


def plan_joints(model: mujoco.MjModel, spots: np.ndarray) -> np.ndarray:
    """Joint targets for each drop spot, each solved from the previous one."""
    qs, q = [], ready_pose(model)
    for p in spots:
        q_new, err = solve_ik(model, p, q_init=q, iters=600)
        if err > 1e-4:
            raise ValueError(f"spot {p} unreachable (err {err:.4f} m)")
        q = q_new
        qs.append(q.copy())
    return np.array(qs)


def _min_jerk(s: float) -> tuple[float, float]:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5, (30 * s**2 - 60 * s**3 + 30 * s**4)


@dataclass
class RunResult:
    mode: str
    reach_err: np.ndarray  # (n_eps, n_targets) parcel placement error, metres
    hold_end_t: np.ndarray  # (n_targets,) seconds
    switch_t: np.ndarray  # (n_eps, 6) seconds, inf if never switched
    rows: list = field(default_factory=list)  # optional logged feature rows
    labels: list = field(default_factory=list)
    probs: list = field(default_factory=list)
    qpos_log: np.ndarray | None = None  # (n_eps, T, 6) true joint angles at render rate
    meas_log: np.ndarray | None = None  # (n_eps, T, 6) what the controller believed
    backup_log: np.ndarray | None = None  # (n_eps, T, 6) bool, joint running on backup
    detector_calls: int = 0


def run(
    episodes: list[Episode],
    mode: str = "primary",
    detector: Detector | None = None,
    tick_steps: int = 50,
    confirm: int = 2,
    threshold: float = 0.5,
    log_rows: bool = False,
    log_qpos_every: int = 0,
    on_tick: Callable[[int, int], None] | None = None,
) -> RunResult:
    """Simulate all episodes in lockstep.

    mode: ``primary`` (trust primary, no detection), ``backup`` (always use the
    backup encoders), ``oracle`` (switch the faulty joint the instant its fault
    starts), ``detector`` (switch when the detector says so).
    """
    if mode == "detector" and detector is None:
        raise ValueError("mode='detector' needs a detector")
    model = load_model()
    dt = model.opt.timestep
    sid = tool_site_id(model)
    lim = torque_limits(model)
    n = len(episodes)
    n_targets = len(episodes[0].spots)
    if n_targets > MAX_TARGETS:
        raise ValueError("too many targets")
    plans = [plan_joints(model, ep.spots) for ep in episodes]
    goal_pts = [np.array([parcel_targets(model, q) for q in plan]) for plan in plans]
    seg_steps = int(round((MOVE_S + HOLD_S) / dt))
    move_steps = int(round(MOVE_S / dt))
    meas_steps = int(round(MEASURE_S / dt))
    total = seg_steps * n_targets
    hold_end_t = np.array([(k + 1) * seg_steps * dt for k in range(n_targets)])

    datas = [mujoco.MjData(model) for _ in range(n)]
    scratch = mujoco.MjData(model)
    sensors = [JointSensors(ep.fault, np.random.default_rng(ep.seed)) for ep in episodes]
    start = ready_pose(model)
    for d in datas:
        d.qpos[:] = start
        mujoco.mj_forward(model, d)

    hist_p = np.zeros((n, LONG, N_JOINTS))
    hist_b = np.zeros((n, LONG, N_JOINTS))
    hist_t = np.zeros((n, LONG, N_JOINTS))
    hist_q = np.zeros((n, LONG, N_JOINTS))
    hist_p[:] = start
    hist_b[:] = start
    hist_q[:] = start
    use_backup = np.zeros((n, N_JOINTS), dtype=bool)
    if mode == "backup":
        use_backup[:] = True
    streak = np.zeros((n, N_JOINTS), dtype=int)
    switch_t = np.full((n, N_JOINTS), np.inf)
    if mode == "backup":
        switch_t[:] = 0.0
    prev_meas = np.tile(start, (n, 1))
    vel = np.zeros((n, N_JOINTS))
    tau = np.zeros((n, N_JOINTS))
    err_acc = np.zeros((n, n_targets))
    res = RunResult(mode=mode, reach_err=np.zeros((n, n_targets)), hold_end_t=hold_end_t, switch_t=switch_t)
    qlog = [] if log_qpos_every else None
    mlog, blog = [], []
    last_meas = np.tile(start, (n, 1))
    tick = 0

    for step in range(total):
        t = step * dt
        k, s_in = divmod(step, seg_steps)
        for i, d in enumerate(datas):
            plan = plans[i]
            q0 = start if k == 0 else plan[k - 1]
            q1 = plan[k]
            sc, sv = _min_jerk(s_in / move_steps)
            q_plan = q0 + (q1 - q0) * sc
            primary, backup = sensors[i].read(t, d.qpos.copy(), tau[i])
            if mode == "oracle":
                f = episodes[i].fault
                if f.active(t) and not use_backup[i, f.joint]:
                    use_backup[i, f.joint] = True
                    switch_t[i, f.joint] = t
            meas = np.where(use_backup[i], backup, primary)
            last_meas[i] = meas
            raw_vel = (meas - prev_meas[i]) / dt
            vel[i] = (1 - VEL_ALPHA) * vel[i] + VEL_ALPHA * raw_vel
            prev_meas[i] = meas
            scratch.qpos[:] = meas
            scratch.qvel[:] = 0.0
            mujoco.mj_forward(model, scratch)
            plan_vel = (q1 - q0) * sv / MOVE_S if s_in < move_steps else 0.0
            u = KP * (q_plan - meas) + KD * (plan_vel - vel[i]) + scratch.qfrc_bias
            tau[i] = np.clip(u, -lim, lim)
            d.ctrl[:] = tau[i]
            mujoco.mj_step(model, d)
            # history (roll by one)
            hist_p[i, :-1] = hist_p[i, 1:]
            hist_b[i, :-1] = hist_b[i, 1:]
            hist_t[i, :-1] = hist_t[i, 1:]
            hist_q[i, :-1] = hist_q[i, 1:]
            hist_p[i, -1] = primary
            hist_b[i, -1] = backup
            hist_t[i, -1] = tau[i] / lim
            hist_q[i, -1] = q_plan
            if s_in >= seg_steps - meas_steps:
                pts = parcel_points(d, sid)
                err_acc[i, k] += np.linalg.norm(pts - goal_pts[i][k], axis=1).mean()
        if qlog is not None and step % log_qpos_every == 0:
            qlog.append(np.array([d.qpos.copy() for d in datas]))
            mlog.append(last_meas.copy())
            blog.append(use_backup.copy())

        if (step + 1) % tick_steps == 0 and step + 1 >= LONG:
            t_now = (step + 1) * dt
            X = np.concatenate(
                [joint_rows(hist_p[i], hist_b[i], hist_t[i], hist_q[i], dt) for i in range(n)]
            )
            y = np.zeros(n * N_JOINTS, dtype=int)
            for i, ep in enumerate(episodes):
                if ep.fault.active(t_now):
                    y[i * N_JOINTS + ep.fault.joint] = 1
            p = None
            if mode == "detector":
                p = np.asarray(detector.predict_proba(X), dtype=float).reshape(n, N_JOINTS)
                res.detector_calls += 1
                flag = p >= threshold
                streak = np.where(flag, streak + 1, 0)
                newly = (streak >= confirm) & ~use_backup
                use_backup |= newly
                switch_t[newly] = t_now
            if log_rows:
                res.rows.append(X)
                res.labels.append(y)
                if p is not None:
                    res.probs.append(p.reshape(-1))
            tick += 1
            if on_tick is not None:
                on_tick(tick, total // tick_steps)

    res.reach_err = err_acc / meas_steps
    if qlog is not None:
        res.qpos_log = np.stack(qlog, axis=1)
        res.meas_log = np.stack(mlog, axis=1)
        res.backup_log = np.stack(blog, axis=1)
    return res


def tick_times(total_s: float, tick_steps: int, dt: float = 0.002) -> np.ndarray:
    steps = np.arange(tick_steps, int(round(total_s / dt)) + 1, tick_steps)
    steps = steps[steps >= LONG]
    return steps * dt


__all__ = ["FEATURES", "Episode", "RunResult", "make_episodes", "run", "SHELF_SPOTS", "sample_fault"]
