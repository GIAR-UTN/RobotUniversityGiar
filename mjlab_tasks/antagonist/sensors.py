"""The robot's own sensors for the antagonist family, added to the G1 +
Revo 2 spec.

Only what the real G1-EDU-U8 itself carries (no camera, no lidar, no
buttons):

* Pelvis IMU -- already in mjlab's G1 MJCF: ``imu_ang_vel`` (gyro),
  ``imu_lin_acc`` (accelerometer). ``imu_lin_vel`` is a simulator-only
  velocimeter and stays out of the actor.
* Torso IMU -- the G1 has a second IMU in the torso (``imu_in_torso``
  site; rt/secondary_imu on the robot). Added here as
  ``imu_torso_ang_vel``, ``imu_torso_lin_acc`` and ``imu_torso_upvector``.
* Fingertip touch -- Revo 2 *Touch* hands sense pressure at the five
  fingertips. One MuJoCo touch sensor per distal phalanx (``<side>_<finger>
  _touch``, normal force in N), over a site that wraps the phalanx's
  collision capsule. 10 in total.
* Joint angles -- every actuated joint's encoder (no extra sensor needed).
"""
from __future__ import annotations

import mujoco

from ..assets.g1_revo2 import FINGERS, SIDES, get_spec as get_g1_revo2_spec

TOUCH_FINGERS = ("thumb", *FINGERS)
TOUCH_SENSORS = tuple(f"{s}_{f}_touch" for s in SIDES for f in TOUCH_FINGERS)
TORSO_IMU = ("imu_torso_ang_vel", "imu_torso_lin_acc", "imu_torso_upvector")
# Site wraps the capsule with some slack: contacts are detected on the
# collision geom's surface, and MuJoCo's touch sensor only counts contact
# points that fall inside the site's volume.
_TOUCH_SITE_SCALE = 1.6


def get_spec() -> mujoco.MjSpec:
    spec = get_g1_revo2_spec()

    torso = spec.site("imu_in_torso")
    spec.add_sensor(name=TORSO_IMU[0], type=mujoco.mjtSensor.mjSENS_GYRO,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=torso.name)
    spec.add_sensor(name=TORSO_IMU[1], type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname=torso.name)
    # Same up-vector convention as the pelvis's imu_upvector (world z in the
    # site frame); on the robot it comes from the IMU's own quaternion.
    spec.add_sensor(name=TORSO_IMU[2], type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS,
                    objtype=mujoco.mjtObj.mjOBJ_BODY, objname="world",
                    reftype=mujoco.mjtObj.mjOBJ_SITE, refname=torso.name)

    for side in SIDES:
        for finger in TOUCH_FINGERS:
            geom = spec.geom(f"{side}_{finger}_distal_collision")
            body = geom.parent
            site = body.add_site(
                name=f"{side}_{finger}_touch_site",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[geom.size[0] * _TOUCH_SITE_SCALE, geom.size[1] * _TOUCH_SITE_SCALE, 0.0],
                pos=list(geom.pos),
                quat=list(geom.quat),
                group=4,
                rgba=[0.1, 0.9, 0.3, 0.3],
            )
            spec.add_sensor(name=f"{side}_{finger}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site.name)
    return spec
