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

"""Inspect the five scripted mobile manipulation replays in MuJoCo."""

import math
from pathlib import Path
import time

from absl import app
from absl import flags
from geometry import layout
import mujoco as mj
import numpy as np

PHYSICS = flags.DEFINE_bool(
    'physics', False, 'Use contact dynamics in kit or warehouse'
)
SCENES = ('bath', 'kit', 'rack', 'warehouse', 'laundry')
ROOT = Path(__file__).resolve().parent
SCENE = flags.DEFINE_enum(
    'scene', 'warehouse', SCENES, 'Which example to replay'
)
CHECK = flags.DEFINE_bool(
    'check', False, 'Run numerical checks without a viewer'
)
MODEL = flags.DEFINE_string(
    'menagerie', 'menagerie', 'Path to MuJoCo Menagerie'
)
COLORS = {
    'white': 'f8f7ef',
    'ceramic': 'faf9f4',
    'metal': '98a2ac',
    'polish': 'cacaca',
    'teal': '218e86',
    'gold': 'eaa327',
    'sea': '769f9c',
    'water': '86c4cb',
    'paper': 'bd8b59',
    'tape': 'e9bd8c',
    'ink': '222a2e',
    'slate': '384455',
    'trim': '171819',
    'stone': 'adaeae',
    'plaster': 'e7e1d5',
    'wood': '996b47',
    'sky': '91ecff',
    'amber': 'a55629',
}


def load(name, root, physics=False):
  with np.load(ROOT / f'{name}.npz', allow_pickle=False) as archive:
    track = {k: archive[k] for k in archive.files}
  spec = mj.MjSpec.from_file(str(Path(root).resolve() / 'dyna_taku/scene.xml'))
  world = spec.worldbody
  spec.visual.global_.offwidth = 1080
  spec.visual.global_.offheight = 1280
  groups = {'world': world}
  for key in track:
    if key in ('cam', 'q'):
      continue
    groups[key] = world.add_body(name='prop_' + key, pos=track[key][0, :3])
    groups[key].add_freejoint()
    home = spec.key('home')
    home.qpos = [*home.qpos, *track[key][0]]

  def add(g, k, p, s, mat, r=0, ang=(0, 0, 0)):
    if k == 'text' or (g == 'world' and p[2] < 0):
      return
    rgba = [*(np.array(list(bytes.fromhex(COLORS[mat]))) / 255), 1]
    body = groups[g]
    if k == 'oval':
      # Keep the bowl hollow. Each pair of loops forms a ring of convex sectors.
      for i, ((a, b, z), (c, d, w)) in enumerate(zip(s, s[1:])):
        for j in range(24):
          mesh = f'{len(spec.meshes)}_sector'
          vertices = []
          for theta in (j * math.pi / 12, (j + 1) * math.pi / 12):
            for rx, ry, h in ((a, b, z), (c, d, w)):
              for delta in (-0.0005, 0.0005):
                vertices.extend((
                    (rx + delta) * math.cos(theta),
                    (ry + delta) * math.sin(theta),
                    h + delta,
                ))
          spec.add_mesh(name=mesh, uservert=vertices)
          body.add_geom(
              type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=p, rgba=rgba
          )
      return
    kind = {
        'ball': mj.mjtGeom.mjGEOM_ELLIPSOID,
        'cyl': mj.mjtGeom.mjGEOM_CYLINDER,
        'box': mj.mjtGeom.mjGEOM_BOX,
    }[k]
    quat = np.zeros(4)
    mj.mju_euler2Quat(quat, np.asarray(ang, dtype=float), 'XYZ')
    roller = physics and name == 'warehouse' and k == 'cyl' and s[0] == 0.034
    if roller:
      body = world.add_body(name=f'roller_{p[1]}', pos=p)
      body.add_joint(type=mj.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0])
      home = spec.key('home')
      home.qpos = [*home.qpos, 0]
      p = [0, 0, 0]
    geom = body.add_geom(type=kind, pos=p, size=s, rgba=rgba, quat=quat)
    # Bearings overlap the fixed frame. Only cartons touch the roller surfaces.
    if roller:
      geom.contype = 2
      geom.conaffinity = 4
    if physics and g in ('parcel', 'next'):
      geom.contype = 5
      geom.conaffinity = 3
    if g.startswith('cable_'):
      geom.contype = 2
      geom.conaffinity = 1

  layout(name, add)
  model = spec.compile()
  data = mj.MjData(model)
  return model, data, track


def pose(model, data, track, i):
  data.qpos[:40] = track['q'][i]
  for g in track:
    if g not in ('cam', 'q'):
      j = model.body('prop_' + g).jntadr[0]
      a = model.jnt_qposadr[j]
      data.qpos[a : a + 7] = track[g][i]
  mj.mj_forward(model, data)


def check(model, data, track):
  wrist = track['q'][:, [26, 27, 28, 35, 36, 37]]
  delta = np.max(np.abs(np.diff(wrist, axis=0)))
  print(f'Peak wrist joint change: {np.rad2deg(delta):.2f} degrees per frame')
  if delta > np.deg2rad(10):
    raise ValueError('Unexpected wrist jump')
  if 'plug' in track:
    # Check lateral alignment for the final straight approach and seating.
    plug = track['plug'][:, :3]
    aligned = plug[plug[:, 0] > -0.125]
    if (
        not len(aligned)
        or np.max(abs(aligned[:, 1:] - [-0.068, 0.862])) > 0.001
    ):
      raise ValueError('Connector missed the socket axis')
    if np.linalg.norm(plug[-1] - [-0.096, -0.068, 0.862]) > 0.001:
      raise ValueError('Connector did not reach its seated position')
  worst_slide = 0.0
  last = None
  # Compare steering axes against travel in each wheel's local frame.
  for i in range(len(track['q'])):
    pose(model, data, track, i)
    hubs = data.xanchor[1:9:2, :2].copy()
    if last is not None:
      yaw = 2 * np.arctan2(data.qpos[6], data.qpos[3])
      theta = data.qpos[7:15:2] + yaw
      lateral = np.sum(
          (hubs - last) * np.column_stack((-np.sin(theta), np.cos(theta))),
          axis=1,
      )
      worst_slide = max(worst_slide, np.max(np.abs(lateral)))
    last = hubs
  print(f'Max lateral hub displacement per frame: {worst_slide*1000:.2f} mm')

  worst = {}
  for i in range(len(track['q'])):
    pose(model, data, track, i)
    if not np.isfinite(data.qpos).all():
      raise ValueError(f'Invalid pose {i}')
    for c in data.contact:
      pair = tuple(
          sorted(model.body(model.geom_bodyid[j]).name for j in c.geom)
      )
      if c.dist < -0.000001 and c.dist < worst.get(pair, (0, 0))[0]:
        worst[pair] = (c.dist, i)
  print(len(track['q']), 'frames')
  for pair, (dist, i) in sorted(worst.items(), key=lambda it: it[1][0])[:15]:
    print(pair, round(dist * 1000, 2), 'mm at frame', i)

  if any(distance < -0.004 for distance, _ in worst.values()):
    raise ValueError('Sampled penetration exceeded 4 mm')
  if worst_slide > 0.008:
    raise ValueError('Check wheel steering and recorded base pose')


def camera(cam, shot):
  cam.lookat[:] = shot[3:6]
  v = shot[3:6] - shot[:3]
  cam.distance = np.linalg.norm(v)
  cam.azimuth = np.degrees(np.arctan2(v[1], v[0]))
  cam.elevation = np.degrees(np.arcsin(v[2] / cam.distance))


def main(argv):
  del argv
  if PHYSICS.value:
    if SCENE.value not in ('kit', 'warehouse'):
      raise app.UsageError('--physics supports kit and warehouse')
    import contact

    model, data, track = load(SCENE.value, MODEL.value, physics=True)
    contact.configure(model, data, track)
    if CHECK.value:
      contact.check(model, data, track)
    else:
      contact.play(model, data, track, camera)
    return
  if SCENE.value == 'laundry':
    import laundry

    laundry.play(CHECK.value, MODEL.value)
    return
  model, data, track = load(SCENE.value, MODEL.value)
  if CHECK.value:
    check(model, data, track)
    return
  from mujoco import viewer

  pose(model, data, track, 0)
  with viewer.launch_passive(model, data) as window:
    start = time.monotonic()
    while window.is_running():
      i = int((time.monotonic() - start) * 24) % len(track['q'])
      with window.lock():
        pose(model, data, track, i)
        camera(window.cam, track['cam'][i])
      window.sync()
      time.sleep(0.008)


if __name__ == '__main__':
  app.run(main)
