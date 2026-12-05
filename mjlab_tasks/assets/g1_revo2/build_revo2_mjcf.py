"""One-off converter: Unitree's official G1 + BrainCo Revo 2 URDF -> two
hand-only MJCF files (revo2_left.xml, revo2_right.xml) + their meshes.

Source (BSD-3-Clause, Unitree Robotics):
  https://github.com/unitreerobotics/unitree_ros
  robots/g1_with_brainco_hand/g1_29dof_mode_15_brainco_hand.urdf

What it does to each hand subtree (everything under <side>_wrist_yaw_link):
  * keeps base2_link, base_link and the 5 fingers;
  * turns the URDF's *_tip joints (revolute with limits 0..0) into fixed
    joints, so the hand has 11 real joints, not 16;
  * drops the tip meshes (pure frames), keeps every other mesh as a visual;
  * adds a fitted-capsule collision geom per finger link plus a box for the
    palm, named *_collision so mjlab's CollisionCfg picks them up;
  * writes <equality><joint> constraints for the 5 coupled distal joints
    (the URDF's <mimic>), since MuJoCo's URDF importer ignores mimic.

Run once (needs `mujoco`):
  python build_revo2_mjcf.py /path/to/g1_with_brainco_hand
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))


def hand_subtree(root: ET.Element, side: str) -> tuple[list, list, list]:
    joints = root.findall("joint")
    children_of: dict[str, list] = {}
    for j in joints:
        children_of.setdefault(j.find("parent").get("link"), []).append(j)
    start = f"{side}_wrist_yaw_link"
    keep_links, keep_joints, mimics = [start], [], []
    stack = [start]
    while stack:
        parent = stack.pop()
        for j in children_of.get(parent, []):
            child = j.find("child").get("link")
            keep_joints.append(j)
            keep_links.append(child)
            stack.append(child)
            m = j.find("mimic")
            if m is not None:
                mimics.append((j.get("name"), m.get("joint"), float(m.get("multiplier", 1.0))))
    links = {l.get("name"): l for l in root.findall("link")}
    return [links[n] for n in keep_links], keep_joints, mimics


def build(src_dir: str, side: str) -> None:
    root = ET.parse(os.path.join(src_dir, "g1_29dof_mode_15_brainco_hand.urdf")).getroot()
    links, joints, mimics = hand_subtree(root, side)
    robot = ET.Element("robot", name=f"revo2_{side}")
    ET.SubElement(robot, "mujoco").append(
        ET.Element("compiler", meshdir="meshes", balanceinertia="true", discardvisual="false", fusestatic="false")
    )
    used_meshes = set()
    for link in links:
        link = ET.fromstring(ET.tostring(link))
        name = link.get("name")
        is_tip = "tip" in name
        for tag in ("visual", "collision"):
            for el in link.findall(tag):
                if tag == "collision" or is_tip or name == f"{side}_wrist_yaw_link":
                    link.remove(el)
                    continue
                mesh = el.find("geometry/mesh")
                fn = os.path.basename(mesh.get("filename"))
                mesh.set("filename", fn)
                used_meshes.add(fn)
        robot.append(link)
    for j in joints:
        j = ET.fromstring(ET.tostring(j))
        if "tip" in j.get("name"):
            j.set("type", "fixed")
            for t in ("axis", "limit", "mimic"):
                el = j.find(t)
                if el is not None:
                    j.remove(el)
        else:
            m = j.find("mimic")
            if m is not None:
                j.remove(m)
        robot.append(j)
    for fn in used_meshes:
        shutil.copy(os.path.join(src_dir, "meshes", fn), os.path.join(HERE, "meshes", fn))

    with tempfile.TemporaryDirectory() as tmp:
        os.symlink(os.path.join(HERE, "meshes"), os.path.join(tmp, "meshes"))
        path = os.path.join(tmp, f"revo2_{side}.urdf")
        ET.ElementTree(robot).write(path)
        spec = mujoco.MjSpec.from_file(path)
    spec.meshdir = os.path.join(HERE, "meshes")

    # Fitted-capsule collisions for the phalanges, a box for the palm.
    for body in spec.bodies:
        if body.name.endswith(("proximal_link", "distal_link", "metacarpal_link",
                               "proximal_Link", "distal_Link", "metacarpal_Link", "base_link")):
            visuals = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]
            if not visuals:
                continue
            v = visuals[0]
            for g in visuals:
                g.contype = 0
                g.conaffinity = 0
                g.group = 2
            c = body.add_geom()
            c.name = body.name.replace("_link", "").replace("_Link", "") + "_collision"
            c.type = mujoco.mjtGeom.mjGEOM_BOX if body.name.endswith("base_link") else mujoco.mjtGeom.mjGEOM_CAPSULE
            c.meshname = v.meshname
            c.pos = v.pos
            c.quat = v.quat
            c.group = 3
            c.mass = 0  # inertia comes from the URDF <inertial>, not the geom
            c.density = 0
    for joint_name, leader, ratio in mimics:
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.name1 = joint_name
        eq.name2 = leader
        eq.data[0:5] = [0.0, ratio, 0.0, 0.0, 0.0]
        eq.name = f"{joint_name}_coupling"
    spec.compile()
    xml = spec.to_xml().replace(os.path.join(HERE, "meshes"), "meshes")
    # Re-root: the wrist_yaw_link body only carried the mount offsets; the G1
    # already has that link, so hoist its children to <worldbody> and the
    # whole file attaches straight onto the G1's wrist (MjSpec.attach).
    tree = ET.ElementTree(ET.fromstring(xml))
    world = tree.getroot().find("worldbody")
    wrist = world.find(f"body[@name='{side}_wrist_yaw_link']")
    for child in list(wrist.findall("body")):
        world.append(child)
    world.remove(wrist)
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    with open(os.path.join(HERE, f"revo2_{side}.xml"), "w") as f:
        f.write(xml)


if __name__ == "__main__":
    src = sys.argv[1]
    for s in ("left", "right"):
        build(src, s)
        print("wrote", os.path.join(HERE, f"revo2_{s}.xml"))
