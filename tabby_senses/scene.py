"""Workshop scene: the MuJoCo Menagerie UR5e arm, turned into a torque-driven robot.

Menagerie's UR5e ships with position servos that read the *true* joint angle
inside the physics engine. A sensor fault could never hurt such a robot, so we
turn every actuator into a plain torque motor and close the loop ourselves on
*measured* joint angles (see ``sim.py``). That is what makes a bad
encoder dangerous, and what makes catching it worth something.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "universal_robots_ur5e"

JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
SHORT_NAMES = ("pan", "lift", "elbow", "wrist1", "wrist2", "wrist3")
N_JOINTS = len(JOINT_NAMES)
HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])

# The workshop: a floor, a parcel shelf and up to 8 drop spots shown as mocap balls.
_WORKSHOP_XML = """
<mujoco model="tabby workshop">
  <include file="{ur5e}"/>
  <statistic center="0.35 0 0.35" extent="0.9"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.25 0.25 0.25" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="150" elevation="-22" offwidth="1280" offheight="960"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.6" rgb2="0.05 0.07 0.12" width="512" height="3072"/>
    <texture type="2d" name="floor" builtin="checker" mark="edge" rgb1="0.22 0.26 0.32" rgb2="0.16 0.19 0.24"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="floor" texture="floor" texuniform="true" texrepeat="5 5" reflectance="0.15"/>
    <material name="wood" rgba="0.55 0.38 0.22 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="floor"/>
    <body name="shelf" pos="0.62 0 0">
      <geom type="box" size="0.03 0.5 0.01" pos="0 0 0.12" material="wood" contype="0" conaffinity="0"/>
      <geom type="box" size="0.03 0.5 0.01" pos="0 0 0.32" material="wood" contype="0" conaffinity="0"/>
      <geom type="box" size="0.03 0.5 0.01" pos="0 0 0.52" material="wood" contype="0" conaffinity="0"/>
      <geom type="box" size="0.02 0.02 0.27" pos="0 -0.5 0.27" material="wood" contype="0" conaffinity="0"/>
      <geom type="box" size="0.02 0.02 0.27" pos="0 0.5 0.27" material="wood" contype="0" conaffinity="0"/>
    </body>
{targets}
  </worldbody>
</mujoco>
"""

_TARGET = (
    '    <body name="target{i}" mocap="true" pos="0 0 -1">'
    '<geom type="sphere" size="0.025" rgba="1 0.75 0.1 0.9" contype="0" conaffinity="0"/></body>'
)

MAX_TARGETS = 8


def workshop_xml() -> str:
    targets = "\n".join(_TARGET.format(i=i) for i in range(MAX_TARGETS))
    return _WORKSHOP_XML.format(ur5e=str(ASSETS / "ur5e.xml"), targets=targets)


def load_model() -> mujoco.MjModel:
    """Load the workshop and swap the position servos for torque motors."""
    spec_xml = workshop_xml()
    # Write next to the assets so mesh paths resolve.
    path = ASSETS / "_workshop.xml"
    path.write_text(spec_xml)
    model = mujoco.MjModel.from_xml_path(str(path))
    for a in range(model.nu):
        lo, hi = model.actuator_forcerange[a]
        model.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
        model.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
        model.actuator_gainprm[a, :] = 0.0
        model.actuator_gainprm[a, 0] = 1.0
        model.actuator_biasprm[a, :] = 0.0
        model.actuator_ctrlrange[a] = (lo, hi)
        model.actuator_ctrllimited[a] = 1
    return model


def torque_limits(model: mujoco.MjModel) -> np.ndarray:
    return model.actuator_forcerange[:, 1].copy()


def tool_site_id(model: mujoco.MjModel) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")


# The gripper holds a 20 cm parcel whose centre sits 12 cm out from the flange.
TCP_OFFSET = np.array([0.0, 0.0, 0.12])
PARCEL_HALF = 0.10
# The two parcel ends, in the flange frame. Placement error is measured on these,
# so a bad wrist reading (which only twists the parcel) still costs accuracy.
PARCEL_POINTS = np.array([[PARCEL_HALF, 0.0, 0.12], [-PARCEL_HALF, 0.0, 0.12]])


def flange_frame(data: mujoco.MjData, sid: int) -> tuple[np.ndarray, np.ndarray]:
    return data.site_xpos[sid].copy(), data.site_xmat[sid].reshape(3, 3).copy()


def tcp_position(data: mujoco.MjData, sid: int) -> np.ndarray:
    pos, rot = flange_frame(data, sid)
    return pos + rot @ TCP_OFFSET


def parcel_points(data: mujoco.MjData, sid: int) -> np.ndarray:
    pos, rot = flange_frame(data, sid)
    return pos + PARCEL_POINTS @ rot.T
