"""Joint sensors and the faults that hit them.

Every joint carries two angle sensors:

* **Primary**: a precise output-side encoder (UR-class, about 0.1 mrad noise).
  The controller trusts it by default.
* **Backup**: a motor-side encoder read through the gearbox. It never fails in
  this world, but it is biased by **backlash** (the reading jumps a few mrad
  when the torque flips sign) and **gear compliance** (the reading lags the
  link by torque / stiffness). Every gearbox also differs from the datasheet
  by up to 35%. So the backup is a "limp home" sensor: it keeps the arm safe,
  but parcels land a few millimetres off.

Faults only hit the primary encoder:

* ``drift``  - bias that grows linearly (loose coupling, thermal creep)
* ``offset`` - sudden step (encoder slipped a count ring)
* ``stuck``  - reading freezes (cable break, frozen firmware)
* ``noise``  - noisy reading (EMI from a nearby motor)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FAULT_KINDS = ("none", "drift", "offset", "stuck", "noise")

PRIMARY_NOISE = 1e-4  # rad
BACKUP_NOISE = 2e-4  # rad
# Backlash half-width per joint (rad): big gearboxes on the base joints.
BACKLASH = np.array([0.004, 0.004, 0.004, 0.003, 0.003, 0.003])
# Gear stiffness per joint (Nm/rad).
STIFFNESS = np.array([25000.0, 25000.0, 20000.0, 6000.0, 6000.0, 6000.0])
BACKLASH_TORQUE = np.array([2.0, 2.0, 2.0, 0.4, 0.4, 0.4])  # Nm, smoothing of the sign flip


@dataclass(frozen=True)
class Fault:
    kind: str = "none"
    joint: int = -1
    onset: float = np.inf  # seconds
    magnitude: float = 0.0  # rate (rad/s) for drift, step (rad) for offset, sigma (rad) for noise

    def active(self, t: float) -> bool:
        return self.kind != "none" and t >= self.onset


def sample_fault(rng: np.random.Generator, healthy_prob: float = 0.25,
                 onset_range: tuple[float, float] = (1.5, 6.0), kinds: tuple[str, ...] = FAULT_KINDS[1:],
                 drift_range: tuple[float, float] = (0.002, 0.03)) -> Fault:
    if rng.random() < healthy_prob:
        return Fault()
    kind = str(rng.choice(kinds))
    joint = int(rng.integers(0, 6))
    onset = float(rng.uniform(*onset_range))
    sign = float(rng.choice([-1.0, 1.0]))
    if kind == "drift":
        mag = sign * rng.uniform(*drift_range)
    elif kind == "offset":
        mag = sign * rng.uniform(0.003, 0.05)
    elif kind == "noise":
        mag = rng.uniform(0.002, 0.02)
    else:  # stuck
        mag = 0.0
    return Fault(kind, joint, onset, float(mag))


GEAR_SPREAD = 0.35  # each gearbox differs from the datasheet by up to +-35%


def gear_error(tau: np.ndarray, backlash: np.ndarray, stiffness: np.ndarray) -> np.ndarray:
    return backlash * np.tanh(tau / BACKLASH_TORQUE) + tau / stiffness


@dataclass
class JointSensors:
    """Sensor model for one arm (6 joints)."""

    fault: Fault
    rng: np.random.Generator
    _stuck_value: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.backlash = BACKLASH * self.rng.uniform(1 - GEAR_SPREAD, 1 + GEAR_SPREAD, 6)
        self.stiffness = STIFFNESS * self.rng.uniform(1 - GEAR_SPREAD, 1 + GEAR_SPREAD, 6)

    def read(self, t: float, q: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (primary, backup) joint angles."""
        primary = q + self.rng.normal(0.0, PRIMARY_NOISE, size=q.shape)
        backup = (
            q
            + gear_error(tau, self.backlash, self.stiffness)
            + self.rng.normal(0.0, BACKUP_NOISE, size=q.shape)
        )
        f = self.fault
        if f.active(t):
            j = f.joint
            if f.kind == "drift":
                primary[j] += f.magnitude * (t - f.onset)
            elif f.kind == "offset":
                primary[j] += f.magnitude
            elif f.kind == "stuck":
                if self._stuck_value is None:
                    self._stuck_value = float(primary[j])
                primary[j] = self._stuck_value + self.rng.normal(0.0, PRIMARY_NOISE)
            elif f.kind == "noise":
                primary[j] += self.rng.normal(0.0, f.magnitude)
        return primary, backup
