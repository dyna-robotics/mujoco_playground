# Copyright 2026 Dyna Robotics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Render cached Taku poses with Blender Cycles. See README for texture setup."""

from math import cos
from math import pi
from math import sin
from pathlib import Path
import sys

from absl import app
import bpy as b
from mathutils import Vector
import numpy as np

b.ops.wm.read_factory_settings(use_empty=True)
scene = b.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 6
scene.view_settings.exposure = -0.67
scene.cycles.use_denoising = True
prefs = b.context.preferences.addons["cycles"].preferences
try:
  prefs.compute_device_type = "METAL"
  prefs.refresh_devices()
  if any(d.type == "METAL" for d in prefs.devices):
    for device in prefs.devices:
      device.use = device.type == "METAL"
    scene.cycles.device = "GPU"
except TypeError:
  pass

scene.cycles.max_bounces = 4
scene.render.resolution_x = 1440
scene.render.resolution_y = 960
scene.render.resolution_percentage = 50 if "--test" in sys.argv else 100
scene.render.use_persistent_data = True
scene.world = b.data.worlds.new("Studio")
scene.world.color = (0.21, 0.25, 0.3)
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"


def material(name, rgb, metal, rough):
  m = b.data.materials.new(name)
  m.use_nodes = True
  shader = m.node_tree.nodes["Principled BSDF"]
  for key, value in [
      ("Base Color", (*rgb, 1)),
      ("Metallic", metal),
      ("Roughness", rough),
  ]:
    shader.inputs[key].default_value = value
  return m


steel = material("Satin stainless", (0.53, 0.56, 0.61), 0.91, 0.32)
rubber = material("Gasket", (0.018, 0.022, 0.029), 0.04, 0.49)
chrome = material("Polished rolled lip", (0.67, 0.69, 0.73), 0.97, 0.15)
black = material("Inner cavity", (0.008, 0.009, 0.012), 0.0, 0.85)
blue = material("Brushed fleece", (0.02, 0.1, 0.34), 0, 0.99)
paint = material("Enamel", (0.054, 0.075, 0.109), 0.44, 0.24)


def link(m, port, source):
  m.node_tree.links.new(source, port)


def bump(m, scale, strength, dist):
  nodes = m.node_tree.nodes
  grain = nodes.new("ShaderNodeTexNoise")
  grain.inputs["Scale"].default_value = scale
  grain.inputs["Detail"].default_value = 2
  relief = nodes.new("ShaderNodeBump")
  relief.inputs["Strength"].default_value = strength
  relief.inputs["Distance"].default_value = dist
  link(m, relief.inputs["Height"], grain.outputs["Fac"])
  link(m, nodes["Principled BSDF"].inputs["Normal"], relief.outputs["Normal"])


bump(steel, 310, 0.23, 0.00032)


def surface(name, points, faces, m, smooth=True):
  geo = b.data.meshes.new(name)
  geo.from_pydata(points, [], faces)
  obj = b.data.objects.new(name, geo)
  scene.collection.objects.link(obj)
  geo.materials.append(m)
  if smooth:
    geo.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
  return obj


def aim(obj, point):
  obj.rotation_euler = (
      (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()
  )


def light(pos, target, energy, width, height, color):
  b.ops.object.light_add(type="AREA", location=pos)
  obj = b.context.object
  aim(obj, target)
  obj.data.shape = "RECTANGLE"
  obj.data.size = width
  obj.data.size_y = height
  obj.data.energy = energy
  obj.data.color = color


import os

import bmesh
from mathutils import Matrix
import mujoco as mj


def tex(m, name, scale, depth, albedo=True):
  ns = m.node_tree.nodes
  sh = ns["Principled BSDF"]
  mapping = ns.new("ShaderNodeVectorMath")
  mapping.operation = "SCALE"
  mapping.inputs["Scale"].default_value = scale
  link(m, mapping.inputs[0], ns.new("ShaderNodeTexCoord").outputs["Object"])

  def sample(kind):
    n = ns.new("ShaderNodeTexImage")
    n.image = b.data.images.load(
        str(Path(f"finishes/{name}_{kind}.jpg").resolve()), check_existing=True
    )
    if kind != "Diffuse":
      n.image.colorspace_settings.name = "Non-Color"
    n.projection = "BOX"
    n.projection_blend = 0.15
    link(m, n.inputs[0], mapping.outputs[0])
    return n.outputs[0]

  if albedo:
    mix = ns.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.77 if name == "concrete_floor_02" else 1
    mix.inputs[1].default_value = sh.inputs[0].default_value
    link(m, mix.inputs[2], sample("Diffuse"))
    link(m, sh.inputs[0], mix.outputs[0])
  node = ns.new("ShaderNodeBump")
  node.inputs["Strength"].default_value = 0.38
  node.inputs["Distance"].default_value = depth
  link(m, node.inputs["Height"], sample("Displacement"))
  link(m, sh.inputs["Normal"], node.outputs["Normal"])
  rough = ns.new("ShaderNodeMapRange")
  rough.inputs[3].default_value = sh.inputs["Roughness"].default_value - 0.13
  rough.inputs[4].default_value = sh.inputs["Roughness"].default_value + 0.12
  link(m, rough.inputs[0], sample("Rough"))
  link(m, sh.inputs["Roughness"], rough.outputs[0])
  return m


def color(name, rgb, metal=0, r=0.45):
  return material(name, rgb, metal, r)


oak = tex(
    color("Oak", (1.4, 1.28, 1.08), 0, 0.41), "wood_table_001", 0.8, 0.0012
)
floor = tex(
    color("Stone", (0.88, 0.95, 1.06), 0, 0.59),
    "concrete_floor_02",
    0.75,
    0.0008,
)
wall = tex(
    color("Plaster", (1.23, 1.2, 1.13), 0, 0.81),
    "plastered_wall_02",
    0.55,
    0.003,
)
paint = color("Graphite", (0.055, 0.072, 0.094), 0.53, 0.31)
bump(paint, 320, 0.32, 0.00024)
white = color("Porcelain", (0.74, 0.73, 0.69), 0.17, 0.26)
blackpanel = color("Smoked glass", (0.009, 0.012, 0.017), 0.34, 0.15)
led = color("LED", (0.24, 0.55, 0.66), 0.16, 0.31)
led.node_tree.nodes["Principled BSDF"].inputs[
    "Emission Color"
].default_value = (
    0.44,
    0.79,
    1,
    1,
)
led.node_tree.nodes["Principled BSDF"].inputs[
    "Emission Strength"
].default_value = 1.7
mats = dict(
    oak=oak,
    wood=oak,
    plaster=wall,
    stone=floor,
    enamel=white,
    slate=paint,
    steel=steel,
    trim=rubber,
    lining=chrome,
    dark=blackpanel,
    sky=led,
    linen=color("Cotton", (0.76, 0.686, 0.57), 0, 0.9),
    oat=color("Flax", (0.32, 0.235, 0.17), 0, 0.9),
    amber=color("Amber", (0.21, 0.064, 0.012), 0.12, 0.2),
)
for name in ["linen", "oat"]:
  bump(mats[name], 110, 0.66, 0.0022)


def boxgeom(size, m, r=0.004):
  x, y, z = size
  p = [(a * x, c * y, d * z) for a in [-1, 1] for c in [-1, 1] for d in [-1, 1]]
  o = surface(
      "panel",
      p,
      [
          (0, 1, 3, 2),
          (4, 6, 7, 5),
          (0, 4, 5, 1),
          (2, 3, 7, 6),
          (0, 2, 6, 4),
          (1, 5, 7, 3),
      ],
      m,
      False,
  )
  if r:
    mod = o.modifiers.new("edge", "BEVEL")
    mod.width = min(r, min(size) * 0.84)
    mod.segments = 4
    mod.harden_normals = True
  return o


def panel(p, s, m, r=0.004):
  o = boxgeom(s, m, r)
  o.location = p
  return o


def primitive(k, size, m):
  if k == 6:
    return boxgeom(
        size, m, 0.021 if m in (mats["linen"], mats["oat"]) else 0.005
    )
  geo = b.data.meshes.new("detail")
  bm = bmesh.new()
  if k in [2, 4]:
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1)
    bmesh.ops.scale(
        bm, vec=size if k == 4 else [size[0]] * 3, verts=bm.verts[:]
    )
  else:
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        segments=64,
        radius1=size[0],
        radius2=size[0],
        depth=size[1] * 2,
    )
  bm.to_mesh(geo)
  bm.free()
  o = b.data.objects.new("detail", geo)
  scene.collection.objects.link(o)
  geo.materials.append(m)
  for f in geo.polygons:
    f.use_smooth = len(f.vertices) <= 4
  if k in [3, 5]:
    mod = o.modifiers.new("radius", "BEVEL")
    mod.width = min(size[0] * 0.35, size[1] * 0.3, 0.005)
    mod.segments = 3
  return o


def xform(pos, rot):
  mat = Matrix(rot.reshape(3, 3).tolist()).to_4x4()
  mat.translation = Vector(pos)
  return mat


def meshobj(model, j, m):
  a = model.mesh_vertadr[j]
  f = model.mesh_faceadr[j]
  pts = model.mesh_vert[a : a + model.mesh_vertnum[j]]
  tris = model.mesh_face[f : f + model.mesh_facenum[j]]
  obj = surface("Taku", pts.tolist(), tris.tolist(), m, len(tris) > 30)
  if m.name == "chest_logo":
    uv = model.mesh_texcoord[model.mesh_texcoordadr[j] :]
    idx = model.mesh_facetexcoord[f : f + len(tris)]
    obj.data.uv_layers.new().data.foreach_set("uv", uv[idx].astype("f").ravel())
  return obj


def finish(model, i):
  j = model.geom_matid[i]
  name = model.mat(j).name if j >= 0 else ""
  rgb = model.mat_rgba[j, :3] if j >= 0 else model.geom_rgba[i, :3]
  if not name:
    name = "costume" + str(rgb)
  if name not in mats:
    fabric = name.startswith("costume")
    m = color(
        name,
        np.maximum(0.004, rgb**2.18) * 0.82,
        0.55 if "silver" in name else 0.015,
        0.74 if fabric else 0.34,
    )
    if fabric:
      bump(m, 104, 0.48, 0.00086)
      m.node_tree.nodes["Principled BSDF"].inputs[
          "Sheen Weight"
      ].default_value = 0.16
    if name == "chest_logo":
      n = m.node_tree.nodes.new("ShaderNodeTexImage")
      n.image = b.data.images.load(
          str(
              Path(
                  "menagerie/dyna_taku/assets/textures/chest_albedo.png"
              ).resolve()
          )
      )
      link(m, m.node_tree.nodes["Principled BSDF"].inputs[0], n.outputs[0])
    mats[name] = m
  return mats[name]


from geometry import layout


def main(argv):
  name = argv[1]
  if name not in ("rack", "kit", "bath", "warehouse"):
    raise ValueError("Choose rack, kit, bath or warehouse")
  path = Path("frames") / name
  path.mkdir(exist_ok=True, parents=True)
  cache = np.load(
      Path(__file__).resolve().parent / f"{name}.npz", allow_pickle=False
  )
  model = mj.MjModel.from_xml_path("menagerie/dyna_taku/scene.xml")
  data = mj.MjData(model)
  scene.cycles.samples = int(os.getenv("SPP", 3))
  scene.cycles.max_bounces = 3
  scene.cycles.diffuse_bounces = 1
  scene.cycles.glossy_bounces = 2
  scene.cycles.denoising_quality = "FAST"
  scene.cycles.use_adaptive_sampling = False
  scene.render.resolution_x = 900
  scene.render.resolution_y = 1080
  scene.render.resolution_percentage = int(os.getenv("PCT", 84))
  scene.render.image_settings.file_format = "PNG"
  scene.render.image_settings.compression = 8
  scene.view_settings.exposure = -0.48
  scene.world.color = (0.32, 0.35, 0.4)
  robot = []
  for i in range(model.ngeom):
    if model.geom_bodyid[i] == 0 or model.geom_group[i] == 3:
      continue
    m = finish(model, i)
    k = model.geom_type[i]
    robot.append((
        meshobj(model, model.geom_dataid[i], m)
        if k == 7
        else primitive(k, model.geom_size[i], m),
        i,
    ))
  mats.update(
      white=white,
      ceramic=color("Ceramic", (0.85, 0.85, 0.81), 0, 0.19),
      polish=chrome,
      metal=steel,
      wood=oak,
      teal=color("teal", (0.018, 0.28, 0.26), 0.23, 0.35),
      gold=color("gold", (0.96, 0.44, 0.032), 0.25, 0.34),
      sea=color("sea", (0.16, 0.37, 0.36), 0.03, 0.22),
      water=color("water", (0.28, 0.54, 0.56), 0.44, 0.095),
      paper=color("Kraft", (0.51, 0.291, 0.128), 0, 0.71),
      tape=color("Tape", (0.64, 0.428, 0.247), 0.02, 0.32),
      ink=blackpanel,
  )
  bump(mats["paper"], 180, 0.54, 0.0007)
  parents = {}

  def parent(group):
    if group not in parents:
      o = b.data.objects.new(group, None)
      scene.collection.objects.link(o)
      parents[group] = o
    return parents[group]

  def build(g, k, p, s, mat, r=0, ang=(0, 0, 0)):
    if g.startswith("cable_"):
      return
    m = mats[mat]
    if k == "box":
      o = boxgeom(s, m, r)
    elif k == "cyl":
      o = primitive(5, s, m)
    elif k == "oval":
      pts = []
      faces = []
      for j in range(96):
        a = 2 * pi * j / 96
        for i, (rx, ry, z) in enumerate(s):
          pts.append((rx * cos(a), ry * sin(a), z))
          if i:
            u = j * len(s) + i
            v = ((j + 1) % 96) * len(s) + i
            faces.append((u - 1, v - 1, v, u))
      o = surface("porcelain", pts, faces, m)
    elif k == "text":
      font = b.data.curves.new("letters", "FONT")
      font.body = s
      font.size = r
      font.align_x = "CENTER"
      font.align_y = "CENTER"
      font.extrude = 0.0003
      o = b.data.objects.new("label", font)
      scene.collection.objects.link(o)
      o.data.materials.append(m)
    else:
      o = primitive(4, s, m)
    o.location = p
    o.rotation_euler = ang
    if g != "world":
      o.parent = parent(g)
    return o

  layout(name, build)
  if name == "rack":
    lead = b.data.curves.new("Cable", "CURVE")
    lead.dimensions = "3D"
    lead.bevel_depth = 0.006
    lead.bevel_resolution = 4
    lead.materials.append(mats["teal"])
    scene.collection.objects.link(b.data.objects.new("Cable", lead))
    spline = lead.splines.new("NURBS")
    spline.points.add(37)
    spline.order_u = 3
    spline.use_endpoint_u = True
    links = [cache[f"cable_{j}"] for j in range(36)]
  if name == "bath":
    light((-0.78, -1.7, 2.47), (-0.3, 0, 0.45), 154, 1.9, 1.7, (1, 0.94, 0.86))
    light((-0.42, 1.41, 2.24), (-0.4, 0, 0.82), 120, 1.7, 1.5, (0.8, 0.91, 1))
    light((-2.5, -0.45, 2.65), (-0.7, 0, 0.9), 87, 0.9, 1.8, (1, 0.91, 0.74))
  else:
    light((1.4, -1.7, 3.4), (-0.3, 0, 0.55), 400, 2, 2, (1, 0.93, 0.86))
    light((-1.45, 1.3, 3.3), (-0.6, 0, 0.8), 370, 2.1, 1.5, (0.78, 0.89, 1))
    light((-2.5, -2, 2.65), (-0.7, 0, 0.93), 230, 1.1, 2.2, (1, 0.95, 0.81))
  b.ops.object.camera_add()
  cam = scene.camera = b.context.object
  cam.data.clip_start = 0.015
  frames = list(map(int, argv[2:])) or range(len(cache["q"]))
  for i in frames:
    file = path / f"{i:04}.png"
    if file.exists():
      continue
    data.qpos[:] = cache["q"][i]
    mj.mj_forward(model, data)
    for o, j in robot:
      o.matrix_world = xform(data.geom_xpos[j], data.geom_xmat[j])
    for g, o in parents.items():
      a = cache[g][i]
      o.location = a[:3]
      o.rotation_mode = "QUATERNION"
      o.rotation_quaternion = a[3:7]
    if name == "rack":
      points = [cache["plug"][i, :3] + [0.019, -0.055, 0]]
      points.extend(link[i, :3] for link in links)
      points.append([-0.153, -0.565, 1.874])
      for knot, point in zip(spline.points, points):
        knot.co = (*point, 1.0)
    shot = cache["cam"][i]
    cam.location = shot[:3]
    aim(cam, shot[3:6])
    cam.data.lens = shot[6]
    scene.render.filepath = str(file.resolve())
    b.ops.render.render(write_still=True)


if __name__ == "__main__":
  app.run(main)
