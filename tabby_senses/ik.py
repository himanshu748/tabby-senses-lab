"""Inverse kinematics on the nominal model: turn shelf drop spots into joint targets."""

from __future__ import annotations

import mujoco
import numpy as np

from .scene import HOME, TCP_OFFSET, parcel_points, tool_site_id


def solve_ik(
    model: mujoco.MjModel,
    target_pos: np.ndarray,
    q_init: np.ndarray | None = None,
    tool_down: bool = True,
    iters: int = 300,
    damping: float = 1e-3,
    tol: float = 1e-5,
) -> tuple[np.ndarray, float]:
    """Damped least squares IK for tool position, keeping the tool pointing down.

    Returns the joint solution and the remaining position error in metres.
    """
    data = mujoco.MjData(model)
    sid = tool_site_id(model)
    q = (HOME if q_init is None else q_init).copy()
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    down = np.array([0.0, 0.0, -1.0])
    err_pos = np.inf
    for _ in range(iters):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        rot = data.site_xmat[sid].reshape(3, 3)
        pos = data.site_xpos[sid] + rot @ TCP_OFFSET
        e_pos = target_pos - pos
        err_pos = float(np.linalg.norm(e_pos))
        mujoco.mj_jac(model, data, jacp, jacr, pos, model.site_bodyid[sid])
        if tool_down:
            z = rot[:, 2]
            e_rot = np.cross(z, down)
            err = np.concatenate([e_pos, 0.5 * e_rot])
            jac = np.vstack([jacp, 0.5 * jacr])
        else:
            err, jac = e_pos, jacp
        if err_pos < tol and (not tool_down or np.linalg.norm(err[3:]) < 1e-4):
            break
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(jac.shape[0]), err)
        q = q + np.clip(dq, -0.2, 0.2)
        q = np.clip(q, model.jnt_range[:, 0], model.jnt_range[:, 1])
    return q, err_pos


def tool_position(model: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    """Tool centre point (parcel centre) for joint angles q."""
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    sid = tool_site_id(model)
    return data.site_xpos[sid] + data.site_xmat[sid].reshape(3, 3) @ TCP_OFFSET


def parcel_targets(model: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    """Where the two parcel ends should be when the arm sits exactly at q."""
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    return parcel_points(data, tool_site_id(model))
