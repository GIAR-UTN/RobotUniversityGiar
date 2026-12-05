"""GIAR's real G1-EDU-U8: mjlab's 29-DOF G1 with two BrainCo Revo 2 hands.

The body is mjlab's own G1 MJCF (same frames, sensors, foot sites and
collision naming every mjlab G1 task relies on). The rubber placeholder hands
are removed and each Revo 2 subtree from revo2_{left,right}.xml (built by
build_revo2_mjcf.py from Unitree's official URDF) is attached to the matching
*_wrist_yaw_link at the URDF's own mount offsets.

Result: 29 body joints + 2 x 11 hand joints. Per hand, 6 are actuated
(thumb_metacarpal, thumb_proximal, index/middle/ring/pinky_proximal) and the
5 distal joints follow their proximal joint through an equality constraint,
like the real hand's linkage. 29 + 12 = 41 actuated DOF, the robot's spec.
"""
from __future__ import annotations

import os

import mujoco

from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec as get_g1_spec

HERE = os.path.dirname(os.path.abspath(__file__))
SIDES = ("left", "right")

FINGERS = ("index", "middle", "ring", "pinky")
# Actuated joints per hand, in BrainCo's command order (Thumb, Thumb_aux,
# Index, Middle, Ring, Pinky) -> URDF names.
def actuated_hand_joints(side: str) -> tuple[str, ...]:
    return (
        f"{side}_thumb_proximal_joint",      # thumb flex
        f"{side}_thumb_metacarpal_joint",    # thumb aux (swing)
        *(f"{side}_{f}_proximal_joint" for f in FINGERS),
    )


ACTUATED_HAND_JOINTS = tuple(j for s in SIDES for j in actuated_hand_joints(s))
COUPLED_HAND_JOINTS = tuple(
    f"{s}_{f}_distal_joint" for s in SIDES for f in ("thumb", *FINGERS)
)


def _hand_spec(side: str) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(os.path.join(HERE, f"revo2_{side}.xml"))
    spec.meshdir = os.path.join(HERE, "meshes")
    return spec


def get_spec() -> mujoco.MjSpec:
    spec = get_g1_spec()
    for side in SIDES:
        wrist = spec.body(f"{side}_wrist_yaw_link")
        for g in list(wrist.geoms):
            if g.meshname == f"{side}_rubber_hand" or g.name == f"{side}_hand_collision":
                spec.delete(g)
        # Attaching the whole hand spec at a frame on the wrist brings its
        # bodies, meshes and the distal-coupling equalities along.
        spec.attach(_hand_spec(side), frame=wrist.add_frame(), prefix="")
    return spec
