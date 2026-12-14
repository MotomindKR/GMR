"""Copy the Bello Mini description from a bello-stack checkout and build the MJCF GMR loads.

usage: python assets/bello_mini/sync_from_bello_stack.py <bello-stack>/descriptions/bello_mini
"""

import re
import shutil
import sys
from pathlib import Path

import mujoco

source = Path(sys.argv[1])
here = Path(__file__).parent

shutil.rmtree(here / "meshes", ignore_errors=True)
(here / "meshes").mkdir()
for mesh in source.glob("meshes/*.stl"):
    shutil.copy2(mesh, here / "meshes")
urdf = (source / "urdf" / "bello_mini.urdf").read_text()
(here / "bello_mini.urdf").write_text(urdf)

robot = mujoco.MjSpec.from_string(re.sub(r'filename="\.\./meshes/([^"]+)\.glb"', r'filename="\1.stl"', urdf))
robot.meshdir = str(here / "meshes")
robot.default.name = "bello_mini"

spec = mujoco.MjSpec()
spec.modelname = "bello_mini"
spec.compiler.degree = False
spec.meshdir = "meshes"
spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.8, 0.8, 0.8, 1])
root = spec.worldbody.add_body(name="bello_mini_root")
root.add_freejoint(name="root_free")
root.add_frame().attach_body(robot.body("pelvis_link"), "", "")
for joint in spec.joints:
    if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
        spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)

spec.compile()
(here / "bello_mini.xml").write_text(spec.to_xml().replace(str(here / "meshes") + "/", ""))
