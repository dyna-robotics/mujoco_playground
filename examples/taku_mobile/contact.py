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

"""Contact-driven payload transfer with prescribed Taku joint motion."""

import time

import mujoco as mj
import numpy as np

SUBSTEPS = 40
FPS = 24
ROBOT_NQ = 40
ROBOT_NV = 39
ROLLER_RADIUS = 0.034


def configure(model, data, track):
  """Approximate a stiff motion source for the prescribed robot and rollers."""
  model.opt.timestep = 1 / (FPS * SUBSTEPS)
  model.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
  model.opt.impratio = 12
  model.dof_armature[:ROBOT_NV] = 1000
  model.geom_friction[:, 0] = 1.3
  model.geom_solref[:, 0] = 0.009
  model.geom_condim[:] = 4
  model.geom_friction[:, 1] = 0.005
  # Two free bodies follow the robot. Only the conveyor has further DOFs.
  model.dof_armature[ROBOT_NV + 12 :] = 1
  for key in track:
    if key in ('cam', 'q'):
      continue
    b = model.body('prop_' + key).id
    mass = 0.65 if 'parcel' in track else 0.18
    model.body_inertia[b] *= mass / model.body_mass[b]
    model.body_mass[b] = mass
  mj.mj_setConst(model, data)


def run(model, data, track, opened=False, measure=False):
  """Yield each frame. No recorded prop pose is used after initialization."""
  conveyor = 'parcel' in track
  q = track['q'].copy()
  # The visual replay leaves a small clearance. Close into the compliant pads.
  for j in (29, 38):
    span = 0.0216 if conveyor else 0.0097
    squeeze = 0.0004 if conveyor else 0.0014
    q[:, j + 1] -= squeeze * np.clip((0.034 - q[:, j + 1]) / span, 0, 1)
    if opened:
      q[:, j + 1] = 0.034
    q[:, j] = -q[:, j + 1]
  mj.mj_resetData(model, data)
  data.qpos[:ROBOT_NQ] = q[0]
  if conveyor:
    speed = 0.222323
    # Both cartons start at belt speed.
    for body in ('prop_parcel', 'prop_next'):
      data.qvel[model.body(body).dofadr[0] + 1] = -speed
  mj.mj_forward(model, data)
  v = np.zeros(model.nv)
  finger = np.array(
      ['gripper_' in model.body(i).name for i in range(model.nbody)]
  )
  payloads = [
      model.body('prop_' + k).id
      for k in (('parcel',) if conveyor else ('leftpart', 'rightpart'))
  ]
  normal = np.zeros(6)
  for i in range(len(q) - 1):
    forces = np.zeros(len(payloads))
    depth = 0.0
    mj.mj_differentiatePos(
        model,
        v,
        1 / FPS,
        np.r_[q[i], data.qpos[ROBOT_NQ:]],
        np.r_[q[i + 1], data.qpos[ROBOT_NQ:]],
    )
    for step in range(SUBSTEPS):
      data.qpos[:ROBOT_NQ] = q[i]
      mj.mj_integratePos(model, data.qpos, v, step * model.opt.timestep)
      data.qvel[:ROBOT_NV] = v[:ROBOT_NV]
      if conveyor:
        data.qvel[ROBOT_NV + 12 :] = speed / ROLLER_RADIUS
      mj.mj_step(model, data)
      if measure:
        for index, c in enumerate(data.contact):
          a, b = model.geom_bodyid[c.geom]
          if a not in payloads and b not in payloads:
            continue
          depth = max(depth, -c.dist)
          if finger[a] or finger[b]:
            mj.mj_contactForce(model, data, index, normal)
            part = b if finger[a] else a
            forces[payloads.index(part)] += normal[0] * model.opt.timestep
    yield i + 1, forces, depth


def check(model, data, track):
  """Check grip, lift, landing and release against an open-jaw control."""
  keys = ('parcel',) if 'parcel' in track else ('leftpart', 'rightpart')
  ids = [model.jnt_qposadr[model.body('prop_' + k).jntadr[0]] for k in keys]
  for opened in (False, True):
    xyz = []
    impulse = []
    worst = 0.0
    for _, forces, depth in run(model, data, track, opened, True):
      xyz.append([data.qpos[a : a + 3].copy() for a in ids])
      impulse.append(forces)
      worst = max(worst, depth)
    path = np.array(xyz)
    loads = np.array(impulse)
    lift = np.max(path[:, :, 2], axis=0) - path[0, :, 2]
    error = np.linalg.norm(path[-1] - [track[k][-1, :3] for k in keys], axis=1)
    print(
        'Open jaws' if opened else 'Transfer',
        'lift (mm)',
        np.round(lift * 1000, 2),
        'landing error (mm)',
        np.round(error * 1000, 2),
        'grip impulse (N s)',
        loads.sum(0).round(3),
        'peak overlap (mm)',
        round(1000 * worst, 3),
    )
    if not np.isfinite(path).all() or not np.isfinite(loads).all():
      raise ValueError('Non-finite state or force')
    if opened:
      if np.any(lift > 0.005) or np.any(loads.sum(0) > 0.001):
        raise ValueError('Unexpected lift or grip with open jaws')
    elif (
        np.any(lift < 0.07)
        or np.any(error > 0.01)
        or np.any(loads.sum(0) < 0.1)
        or np.any(loads[-3:] > 1e-5)
        or worst > 0.004
    ):
      raise ValueError('Check grasp, release, penetration and placement')


def play(model, data, track, camera):
  from mujoco import viewer

  with viewer.launch_passive(model, data) as window:
    while window.is_running():
      frames = run(model, data, track)
      start = time.monotonic()
      for _ in range(len(track['q']) - 1):
        if not window.is_running():
          return
        with window.lock():
          frame, _, _ = next(frames)
          camera(window.cam, track['cam'][frame])
        window.sync()
        time.sleep(max(0, start + frame / FPS - time.monotonic()))
