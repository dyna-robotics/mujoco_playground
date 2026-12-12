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

"""Replay the Dyna towel cache using the original robot appearance."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

import mujoco as mj
import numpy as np

URL = "https://github.com/dyna-robotics/mujoco_playground/releases/download/taku-v1.3.0/Taku-Towel-v1.3.zip"
SHA = "418583ebc814404eedd696d77770862c0fc7388dae63cb2f65bb1b672b90058d"
CACHE = Path(__file__).resolve().parent / "towel_data_v13"


def fetch():
  """Extract only numeric arrays and the cloth texture from the pinned release."""
  files = ["room-q.npy", "towel.npz", "dobby.png"]
  if all((CACHE / f).is_file() for f in files):
    return
  CACHE.mkdir(exist_ok=True)
  archive = CACHE.parent / "Taku-Towel-v1.3.zip"
  if not archive.exists():
    partial = CACHE / "download.part"
    subprocess.run(
        ["curl", "-fL", "--retry", "2", "-o", str(partial), URL], check=True
    )
    archive = partial
  with archive.open("rb") as src:
    if hashlib.file_digest(src, "sha256").hexdigest() != SHA:
      raise ValueError(f"Invalid laundry archive: {archive}")
  with zipfile.ZipFile(archive) as z:
    for f in files:
      tmp = CACHE / (f + ".tmp")
      with z.open("towel/" + f) as data, tmp.open("wb") as out:
        shutil.copyfileobj(data, out)
      tmp.replace(CACHE / f)
  if archive.parent == CACHE:
    archive.unlink()


pi = np.pi
sin, cos = np.sin, np.cos

parts = []


def numbers(values):
  return " ".join(f"{n:.7g}" for n in values)


def shape(kind, pos, size, color, extra=""):
  parts.append(
      f'<geom type="{kind}" pos="{numbers(pos)}" size="{numbers(size)}"'
      f' material="{color}" {extra}/>'
  )


def box(pos, size, color):
  shape("box", pos, size, color)


def disk(x, r, w, color):
  shape("cylinder", [x, 0, 0], [r, w], color, 'quat="1 0 1 0"')


def ring(x, r, w, color, count=112):
  for angle in np.arange(count) * 2 * pi / count:
    shape(
        "box",
        [x, r * cos(angle), r * sin(angle)],
        [w[0], w[1], (r + w[1]) * pi / count * 1.003],
        color,
        f'euler="{angle} 0 0" contype="2" conaffinity="1"',
    )


colors = dict(
    plaster=".76 .68 .57",
    oak=".57 .39 .25",
    linen=".95 .93 .85",
    oat=".72 .65 .53",
    amber=".62 .31 .09",
    slate=".20 .255 .31",
    trim=".058 .078 .105",
    steel=".61 .68 .74",
    enamel=".83 .86 .88",
    dark=".026 .039 .06",
    sky=".24 .88 .99",
    glass=".35 .58 .68 .19",
    wood=".71 .47 .29",
    blue=".055 .25 .84",
    lining=".36 .43 .51",
    ink=".075 .105 .15",
)
materials = "".join(
    f'<material name="{k}" rgba="{v if len(v.split()) == 4 else v + " 1"}"'
    ' specular=".35" shininess=".45"/>'
    for k, v in colors.items()
)
# The dryer faces -X, with a recessed drum and a hinged, glazed porthole.
parts.append('<body name="dryer" pos=".735 .045 .69">')
for side in [-1, 1]:
  box([0.345, side * 0.325, -0.155], [0.345, 0.055, 0.505], "slate")
  box([0.34, side * 0.33, -0.675], [0.29, 0.029, 0.015], "trim")
  for z in [-0.45, -0.19, 0.07]:
    box([0.35, side * 0.381, z], [0.248, 0.002, 0.005], "trim")
box([0.345, 0, -0.465], [0.345, 0.27, 0.195], "slate")
box([0.345, 0, 0.31], [0.345, 0.27, 0.04], "slate")
box([0.345, 0, 0.435], [0.345, 0.379, 0.085], "trim")
box([0.345, 0, 0.529], [0.355, 0.389, 0.009], "slate")
box([-0.004, 0, 0.436], [0.007, 0.366, 0.07], "dark")
shape(
    "cylinder", [-0.031, 0.17, 0.437], [0.046, 0.022], "steel", 'quat="1 0 1 0"'
)
shape(
    "cylinder", [-0.055, 0.17, 0.437], [0.041, 0.003], "slate", 'quat="1 0 1 0"'
)
box([-0.06, 0.17, 0.465], [0.002, 0.002, 0.009], "sky")
for i in range(5):
  box([-0.013, 0.052 - i * 0.029, 0.438], [0.002, 0.009, 0.003], "steel")
for y in [-0.188, -0.245]:
  for z in [0.469, 0.438, 0.407]:
    box([-0.013, y, z], [0.002, 0.017, 0.0025], "sky")
  for offset in [-0.016, 0.016]:
    for z in [0.453, 0.423]:
      box([-0.013, y + offset, z], [0.002, 0.002, 0.012], "sky")
shape(
    "cylinder", [-0.016, -0.319, 0.437], [0.017, 0.005], "sky", 'quat="1 0 1 0"'
)
disk(0.613, 0.29, 0.008, "lining")
disk(0.6, 0.085, 0.013, "steel")
ring(0.30, 0.266, [0.31, 0.009], "steel")
ring(0.045, 0.249, [0.012, 0.008], "lining")
ring(0.062, 0.251, [0.005, 0.004], "steel")
ring(0.576, 0.247, [0.009, 0.01], "steel")
for theta in np.arange(3) * 2 * pi / 3:
  shape(
      "capsule",
      [0.325, 0.246 * cos(theta), 0.246 * sin(theta)],
      [0.031, 0.204],
      "steel",
      'quat="1 0 1 0" contype="0" conaffinity="0"',
  )
for row in range(17):
  for theta in (np.arange(68) + 0.5 * (row % 2)) * 2 * pi / 68:
    shape(
        "cylinder",
        [0.092 + row * 0.028, 0.256 * cos(theta), 0.256 * sin(theta)],
        [0.0037, 0.0016],
        "trim",
        f'euler="{theta - pi / 2} 0 0" contype="0" conaffinity="0"',
    )

ring(0.014, 0.281, [0.015, 0.028], "trim")
ring(-0.005, 0.257, [0.01, 0.012], "steel")
for radius, count in [
    (0.122, 22),
    (0.15, 27),
    (0.18, 33),
    (0.21, 38),
    (0.235, 43),
]:
  for a in np.arange(count) * 2 * pi / count:
    shape(
        "cylinder",
        [0.602, radius * cos(a), radius * sin(a)],
        [0.005, 0.002],
        "trim",
        'quat="1 0 1 0" contype="0" conaffinity="0"',
    )
parts.append(
    '<body name="hinge" pos="-.037 .295 0"><joint name="door" type="hinge"'
    ' axis="0 0 -1" range="0 2.05"/><body pos="0 -.295 0">'
)
ring(0, 0.279, [0.024, 0.03], "steel")
ring(-0.012, 0.244, [0.021, 0.018], "trim")
ring(-0.035, 0.264, [0.003, 0.003], "lining")
ring(-0.034, 0.231, [0.002, 0.002], "steel")
disk(0, 0.23, 0.007, "glass")
box([-0.033, -0.276, 0], [0.016, 0.018, 0.093], "steel")
parts.append("</body></body></body>")

# Mirror the laundry room arrangement with the white washer on the far side.
washer = "".join(parts).replace(
    'name="dryer" pos=".735 .045 .69"', 'name="washer" pos=".735 .925 .69"'
)
washer = washer.replace('material="slate"', 'material="enamel"').replace(
    'name="hinge"', 'name="washer_hinge"'
)
washer = washer.replace(
    '<joint name="door" type="hinge" axis="0 0 -1" range="0 2.05"/>', ""
).replace('name="washer_hinge"', 'name="washer_hinge" euler="0 0 -1.86"')
parts.append(washer)
box([0.726, 1.153, 1.126], [0.015, 0.122, 0.065], "enamel")
box([0.709, 1.153, 1.144], [0.006, 0.083, 0.008], "lining")
box([0.731, 0.925, 0.145], [0.008, 0.368, 0.004], "lining")
# Storage, towels and a wheeled linen basket.
box([1.53, 0, 1.55], [0.025, 5, 1.55], "plaster")
box([-2, 2.54, 1.55], [9, 0.025, 1.55], "plaster")
box([0, 2.49, 0.055], [5, 0.026, 0.055], "enamel")
for level in [0.15, 0.54, 0.93, 1.32, 1.71]:
  box([0.674, 2.223, level], [0.68, 0.244, 0.016], "oak")
for x in [0.018, 1.33]:
  for y in [1.998, 2.445]:
    box([x, y, 0.876], [0.015, 0.015, 0.876], "steel")
for x in [0.252, 0.664, 1.076]:
  for z in [0.19, 0.58, 1.36]:
    for j in range(4):
      box(
          [x + 0.006 * cos(j * 5), 2.19, z + 0.053 * j],
          [0.177, 0.181, 0.025],
          "linen" if j % 3 else "oat",
      )
for i in range(6):
  x = 0.23 + i * 0.17
  shape(
      "cylinder",
      [x, 2.14, 1.064],
      [0.057, 0.116],
      "enamel" if i % 2 else "amber",
  )
  shape("cylinder", [x, 2.14, 1.21], [0.025, 0.031], "trim")


def rod(a, b, r, mat):
  parts.append(
      f'<geom type="capsule" fromto="{numbers(a + b)}" size="{r}"'
      f' material="{mat}"/>'
  )


for x in [-1.67, -1.06]:
  for y in [0.96, 1.68]:
    shape("cylinder", [x, y, 0.055], [0.055, 0.019], "trim", 'quat="1 1 0 0"')
    rod([x, y, 0.08], [x, y, 0.842], 0.012, "trim")
for z in [0.14, 0.49, 0.57, 0.65, 0.73, 0.82]:
  for y in [0.96, 1.68]:
    rod(
        [-1.67, y, z],
        [-1.06, y, z],
        0.008 if z < 0.8 else 0.022,
        "trim" if z < 0.8 else "enamel",
    )
  for x in [-1.67, -1.06]:
    rod(
        [x, 0.96, z],
        [x, 1.68, z],
        0.008 if z < 0.8 else 0.022,
        "trim" if z < 0.8 else "enamel",
    )
for i in range(11):
  for y in [0.96, 1.68]:
    rod(
        [-1.65 + i * 0.057, y, 0.49],
        [-1.65 + i * 0.057, y, 0.82],
        0.004,
        "trim",
    )
  for x in [-1.67, -1.06]:
    rod([x, 0.98 + i * 0.067, 0.49], [x, 0.98 + i * 0.067, 0.82], 0.004, "trim")
box([-1.365, 1.32, 0.49], [0.31, 0.36, 0.016], "trim")
for i in range(11):
  shape(
      "ellipsoid",
      [
          -1.36 + 0.104 * sin(i * 3.8),
          1.32 + 0.135 * cos(i * 2),
          0.53 + 0.03 * i,
      ],
      [0.174, 0.181, 0.083],
      "linen" if i % 3 else "oat",
      f'euler="0 .21 {i}"',
  )
fetch()
fabric = np.load(CACHE / "towel.npz", allow_pickle=False)
frames = fabric["frames"]
faces = fabric["faces"]
seed = frames[120]
uv = fabric["uv"].copy()
uv[:, 1] = 1 - uv[:, 1]


def unit_normals(points):
  normal = np.zeros_like(points)
  a, b, c = points[faces].transpose(1, 0, 2)
  fn = np.cross(b - a, c - a)
  for ids in faces.T:
    np.add.at(normal, ids, fn)
  return normal / np.maximum(
      np.linalg.norm(normal, axis=1, keepdims=True), 1e-10
  )


materials += (
    '<texture type="2d" name="knit" file="TOWEL_TEXTURE"/><material'
    ' name="terry" texture="knit" specular="0" shininess=".12" rgba="1 1 1 1"/>'
)


def make_spec(root):
  robot = (Path(root) / "dyna_taku/taku.xml").resolve()
  xml = f"""<mujoco><compiler angle="radian"/><include file="{robot}"/>
    <statistic extent="3"/><visual><map fogstart="1.3" fogend="2.7" zfar="25"/><rgba fog=".75 .78 .82 1" haze=".75 .78 .82 1"/><global offwidth="1600" offheight="1000" fovy="34"/><quality shadowsize="2048" offsamples="4"/>
    <headlight ambient=".44 .45 .48" diffuse=".24 .24 .24" specular=".16 .16 .16"/></visual>
    <asset>{materials}<texture type="skybox" builtin="gradient" rgb1=".71 .75 .8" rgb2=".64 .68 .73" width="256" height="256"/><mesh name="towel" smoothnormal="true" texcoord="{numbers((uv).ravel())}" vertex="{numbers(seed.ravel())}" face="{numbers(faces.ravel())}"/>
    <texture name="tiles" type="2d" builtin="checker" width="512" height="512" rgb1=".70 .58 .44" rgb2=".73 .61 .48" mark="edge" markrgb=".56 .45 .34"/>
    <material name="stone" texture="tiles" texrepeat=".39 2.8" texuniform="true"/>
    </asset><worldbody>
    <light type="directional" pos="-1 -1 3.7" dir=".38 .28 -1" diffuse=".39 .38 .36" cutoff="55"/>
    <light type="directional" pos="1 2 3" dir="0 -1 -1" diffuse=".19 .22 .26" castshadow="false"/>
    <geom type="plane" size="20 20 .1" material="stone"/>
    <geom name="garment" type="mesh" mesh="towel" material="terry" contype="0" conaffinity="0"/>
    {"".join(parts)}</worldbody></mujoco>"""
  # Resolve the included model's relative assets on all MuJoCo versions.
  xml = xml.replace(
      f'<include file="{robot}"/>',
      robot.read_text()
      .split(">", 1)[1]
      .rsplit("</mujoco>", 1)[0]
      .replace('meshdir="assets"', f'meshdir="{robot.parent}/assets"'),
  )

  xml = xml.replace("TOWEL_TEXTURE", str(CACHE / "dobby.png"))
  return mj.MjSpec.from_string(
      xml.replace('file="assets/', f'file="{robot.parent}/assets/')
  )


def ease(x):
  x = np.clip(x, 0, 1)
  return x * x * x * (10 + x * (-15 + 6 * x))


def sample(clock):
  points = frames[round(clock * 24)].copy()
  normal = unit_normals(points)
  u, v = uv.T
  # A soft corrugated weave rest profile, fading out at both grips.
  wave = (
      0.010 * np.sin(19 * u + 1.6 * np.sin(4 * v) + 0.6 * v)
      + 0.005 * np.sin(31 * u + 3 * v)
      + 0.0017 * np.sin(62 * u - 6 * v)
  )
  free = ease((clock - 3.45) / 1.2) * (1 - ease((clock - 12.7) / 1.1))
  points += normal * (wave * free * np.clip(0.25 + 3 * v, 0, 1))[:, None]
  return points, normal


poses = np.load(CACHE / "room-q.npy", allow_pickle=False)


def play(check, root):
  model = make_spec(root).compile()
  if check:
    minimum = np.full(2, np.inf)
    for i, q in enumerate(poses):
      clock = i / 24
      points, _ = sample(clock)
      assert np.isfinite(points).all()
      # After release and settling, test the open drum before withdrawal
      # finishes and through the end of the native replay.
      if i >= 380:
        radial_distance = np.hypot(points[:, 1] - 0.045, points[:, 2] - 0.69)
        if (
            points[:, 0].min() < 0.756
            or points[:, 0].max() > 1.302
            or radial_distance.max() > 0.239
        ):
          raise ValueError(f"Towel outside dryer at frame {i}")
      for j, (center, angle) in enumerate(((0.925, 1.86), (0.045, q[-1]))):
        u = points[:, 0] - 0.698
        v = points[:, 1] - center - 0.295
        axial = abs(np.cos(angle) * u - np.sin(angle) * v)
        radial = np.hypot(
            np.sin(angle) * u + np.cos(angle) * v + 0.295, points[:, 2] - 0.69
        )
        minimum[j] = min(
            minimum[j], np.maximum(axial - 0.036, radial - 0.313).min()
        )
    data = mj.MjData(model)
    dryer = model.body("dryer").id
    for i in range(285, 420):
      for step in range(8):
        data.qpos[:] = poses[i] + step / 8 * (poses[i + 1] - poses[i])
        mj.mj_forward(model, data)
        for contact in data.contact:
          bodies = model.geom_bodyid[contact.geom]
          if (
              dryer in bodies
              and any(0 < b < dryer for b in bodies)
              and contact.dist < -1e-5
          ):
            raise ValueError(f"Robot overlaps dryer at frame {i} + {step}/8")
    if min(minimum) <= 0.003:
      raise ValueError("Insufficient door clearance")
    print("Min. vertex clearance in mm (washer, dryer):", minimum * 1000)
    return
  from mujoco import viewer

  data = mj.MjData(model)
  mesh = model.mesh("towel").id
  garment = model.geom("garment").id
  model.geom_pos[garment] = 0
  model.geom_quat[garment] = [1, 0, 0, 0]

  def update(i):
    data.qpos[:] = poses[i]
    mj.mj_forward(model, data)
    points, normal = sample(i / 24)
    a = model.mesh_vertadr[mesh]
    b = model.mesh_normaladr[mesh]
    model.mesh_vert[a : a + len(points)] = points
    model.mesh_normal[b : b + len(normal)] = normal

  update(0)
  with viewer.launch_passive(model, data) as window:
    with window.lock():
      window.cam.lookat[:] = [0.07, 0.48, 0.85]
      window.cam.azimuth = 78
      window.cam.elevation = -19
      window.cam.distance = 3.86
      window.opt.geomgroup[3:] = 0
      window.opt.sitegroup[:] = 0
    start = time.monotonic()
    last = -1
    while window.is_running():
      i = int((time.monotonic() - start) * 24) % len(poses)
      if i != last:
        with window.lock():
          update(i)
        window.update_mesh(mesh)
        window.sync()
        last = i
      time.sleep(0.006)
