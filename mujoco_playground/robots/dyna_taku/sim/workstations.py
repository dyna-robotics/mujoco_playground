# Copyright 2026 Google LLC
# Modified by Dyna Robotics in 2026 for the workstation examples.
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


"""Tabletop layouts for simplified Taku pick-and-place experiments."""

import mujoco
from mujoco_playground.robots.dyna_taku.sim import constant
from mujoco_playground.robots.dyna_taku.sim import scene

LAYOUTS = ("packing", "amenities", "fixture")
_INK = (0.095, 0.125, 0.15, 1)
_PAPER = (0.98, 0.95, 0.86, 1)
_OAK = (0.71, 0.50, 0.32, 1)
_TEAL = (0.09, 0.49, 0.47, 1)
_GOLD = (0.99, 0.61, 0.14, 1)
_KRAFT = (0.67, 0.43, 0.24, 1)
_TABLE = 0.735


def _box(body, pos, half, color, *, visual=False):
  return body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=pos,
      size=half,
      rgba=color,
      **(dict(contype=0, conaffinity=0, mass=0) if visual else {}),
  )


def _tray(world, width, height, color):
  tray = world.add_body(name="destination", pos=[0.53, -0.09, _TABLE])
  _box(tray, [0, 0, 0.005], [0.127, width, 0.005], color)
  for side in (-1, 1):
    _box(
        tray,
        [0, side * (width - 0.004), height / 2],
        [0.127, 0.004, height / 2],
        color,
    )
    _box(
        tray,
        [side * 0.123, 0, height / 2],
        [0.004, width - 0.008, height / 2],
        color,
    )
  return tray


def _item(spec, layout, position, index):
  body = spec.worldbody.add_body(name=f"item_{index}", pos=position)
  body.add_freejoint()
  if layout == "packing":
    _box(body, [0, 0, 0], [0.028, 0.023, 0.044], (_GOLD, _TEAL, _PAPER)[index])
    _box(body, [0, 0, 0.0442], [0.015, 0.022, 0.0003], _PAPER, visual=True)
    for j in range(5):
      _box(
          body,
          [-0.01 + j * 0.004, 0, 0.0446],
          [0.001, 0.013, 0.0002],
          _INK,
          visual=True,
      )
  elif layout == "amenities":
    for z, r, h, color in (
        (0, 0.023, 0.048, (_TEAL, _PAPER, _GOLD)[index]),
        (0.057, 0.014, 0.009, _INK),
    ):
      body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, z],
          size=[r, h, 0],
          rgba=color,
      )
    body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.0235, 0.014, 0],
        rgba=_PAPER,
        mass=0,
        contype=0,
        conaffinity=0,
    )
  else:
    # Stepped cylindrical blanks sit in individual fixture pockets.
    for z, radius, half_height, color in (
        (-0.031, 0.028, 0.007, _INK),
        (0, 0.022, 0.024, (0.67, 0.72, 0.77, 1)),
        (0.031, 0.018, 0.007, _GOLD),
    ):
      body.add_geom(
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[0, 0, z],
          size=[radius, half_height, 0],
          rgba=color,
      )
  home = spec.key(constant.HOME_KEYFRAME)
  home.qpos = [*home.qpos, *position, 1, 0, 0, 0]


def workstation(layout: str) -> mujoco.MjSpec:
  """Build a Taku workbench with three free objects and a receiving tray."""
  if layout not in LAYOUTS:
    raise ValueError(f"Expected one of {LAYOUTS}, got {layout!r}")
  spec = scene.taku()
  world = spec.worldbody
  world.add_light(
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      pos=[-1, -1, 3],
      dir=[0.4, 0.4, -1],
      diffuse=[0.48, 0.46, 0.43],
      ambient=[0.26, 0.26, 0.28],
  )
  world.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      rgba=[0.73, 0.72, 0.70, 1],
  )
  top, rim, height, half = {
      "packing": (_INK, _KRAFT, 0.106, 0.044),
      "amenities": (_OAK, _PAPER, 0.025, 0.048),
      "fixture": ((0.40, 0.52, 0.55, 1), _INK, 0.022, 0.038),
  }[layout]
  bench = world.add_body(name="bench", pos=[0.68, 0, _TABLE])
  _box(bench, [0, 0, -0.023], [0.32, 0.55, 0.023], top)
  for x in (-0.27, 0.27):
    for y in (-0.50, 0.50):
      _box(bench, [x, y, -0.3905], [0.025, 0.025, 0.3445], _INK)
  tray = _tray(world, 0.107, height, rim)
  if layout == "packing":
    flap = tray.add_body(name="flap", pos=[0, -0.103, height + 0.003])
    flap.add_joint(
        name="crease",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1, 0, 0],
        limited=True,
        range=[-1.5708, 0.4],
        damping=0.012,
        frictionloss=0.04,
    )
    _box(flap, [0, 0, 0.051], [0.118, 0.002, 0.051], _KRAFT)
    _box(flap, [0, -0.0022, 0.051], [0.021, 0.0003, 0.051], _OAK, visual=True)
    home = spec.key(constant.HOME_KEYFRAME)
    home.qpos = [*home.qpos, 0]
    _box(tray, [0.1275, 0, 0.036], [0.001, 0.054, 0.018], _PAPER, visual=True)
    for j in range(10):
      _box(
          tray,
          [0.129, -0.032 + j * 0.006, 0.036],
          [0.001, 0.0015, 0.012],
          _INK,
          visual=True,
      )
  if layout == "fixture":
    for x in (-0.107, -0.035, 0.037, 0.109):
      _box(tray, [x, 0, 0.019], [0.003, 0.095, 0.009], _GOLD)
    _box(tray, [0, 0, 0.019], [0.11, 0.004, 0.009], _GOLD)
  for i in range(3):
    if i == 0:
      pos = [0.52, -0.34, _TABLE + half + 0.001]
    else:
      pos = [0.459 + i * 0.072, -0.04, _TABLE + 0.01 + half + 0.001]
    _item(spec, layout, pos, i)
  return spec
