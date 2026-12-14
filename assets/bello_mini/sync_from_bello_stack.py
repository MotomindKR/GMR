"""Copy the Bello Mini description from a bello-stack checkout and build the MJCF GMR loads.

MuJoCo cannot load the GLB visuals, so each is split per material into STL parts, each a
visual geom in that material's colour, as bello-sim's `split_materials` does.

usage: python assets/bello_mini/sync_from_bello_stack.py <bello-stack>/descriptions/bello_mini
"""

import json
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np

source = Path(sys.argv[1])
here = Path(__file__).parent
COMPONENT_TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
TRIANGLE = np.dtype(
    [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)


def split_materials(glb):
    """Return (rgba, triangles) per material of the default scene, material-less first."""
    data = glb.read_bytes()
    (json_length,) = struct.unpack_from("<I", data, 12)
    gltf = json.loads(data[20 : 20 + json_length])
    blob = data[28 + json_length :]

    def read(index, width):
        accessor = gltf["accessors"][index]
        view = gltf["bufferViews"][accessor["bufferView"]]
        dtype = np.dtype(COMPONENT_TYPES[accessor["componentType"]])
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stride = view.get("byteStride", dtype.itemsize * width)
        return np.ndarray(
            (accessor["count"], width), dtype, blob, offset, (stride, dtype.itemsize)
        )

    groups = {}
    nodes = list(gltf["scenes"][gltf.get("scene", 0)]["nodes"])
    while nodes:
        node = gltf["nodes"][nodes.pop(0)]
        assert not {"matrix", "translation", "rotation", "scale"} & node.keys(), (
            "node transforms unsupported"
        )
        nodes[:0] = node.get("children", [])
        for primitive in (
            gltf["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []
        ):
            assert primitive.get("mode", 4) == 4, (
                "visual GLB requires triangle primitives"
            )
            material = primitive.get("material")
            pbr = (
                gltf["materials"][material].get("pbrMetallicRoughness", {})
                if material is not None
                else {}
            )
            assert "baseColorTexture" not in pbr, (
                "textured GLB requires an explicit texture importer"
            )
            triangles = read(primitive["attributes"]["POSITION"], 3)[
                read(primitive["indices"], 1).reshape(-1, 3)
            ]
            default = (pbr.get("baseColorFactor", [1, 1, 1, 1]), [])
            groups.setdefault(material, default)[1].append(triangles)
    return [groups[m] for m in sorted(groups, key=lambda m: -1 if m is None else m)]


def write_stl(path, triangles):
    triangles = np.concatenate(triangles).astype(np.float64)
    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    records = np.zeros(len(triangles), TRIANGLE)
    records["normal"] = np.divide(
        normal, length, out=np.zeros_like(normal), where=length > 1e-12
    )
    records["vertices"] = triangles
    path.write_bytes(bytes(80) + struct.pack("<I", len(records)) + records.tobytes())


def linear_to_srgb(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


shutil.rmtree(here / "meshes", ignore_errors=True)
(here / "meshes").mkdir()
urdf = (source / "urdf" / "bello_mini.urdf").read_text()
(here / "bello_mini.urdf").write_text(urdf)

document = ET.fromstring(urdf)
colors = {}
for link in document.iter("link"):
    for visual in link.findall("visual"):
        index = list(link).index(visual)
        link.remove(visual)
        mesh = Path(visual.find("geometry/mesh").get("filename"))
        for i, (rgba, triangles) in enumerate(split_materials(source / "urdf" / mesh)):
            part = deepcopy(visual)
            part.set("name", f"{visual.get('name')}_material_{i}")
            part.find("geometry/mesh").set("filename", f"{mesh.stem}_material_{i}.stl")
            write_stl(here / "meshes" / f"{mesh.stem}_material_{i}.stl", triangles)
            colors[part.get("name")] = [*map(linear_to_srgb, rgba[:3]), rgba[3]]
            link.insert(index + i, part)

robot = mujoco.MjSpec.from_string(ET.tostring(document, encoding="unicode"))
robot.meshdir = str(here / "meshes")
robot.default.name = "bello_mini"
for name, rgba in colors.items():
    robot.geom(name).rgba = rgba
for geom in robot.geoms:
    if geom.contype or geom.conaffinity:
        geom.group = 3

spec = mujoco.MjSpec()
spec.modelname = "bello_mini"
spec.compiler.degree = False
spec.meshdir = "meshes"
spec.worldbody.add_light(
    pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
)
spec.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[0, 0, 0.05],
    rgba=[0.8, 0.8, 0.8, 1],
)
root = spec.worldbody.add_body(name="bello_mini_root")
root.add_freejoint(name="root_free")
root.add_frame().attach_body(robot.body("pelvis_link"), "", "")
for joint in spec.joints:
    if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
        spec.add_actuator(
            name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT
        )

spec.compile()
(here / "bello_mini.xml").write_text(
    spec.to_xml().replace(str(here / "meshes") + "/", "")
)
