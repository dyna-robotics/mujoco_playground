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

"""Rebuild one scripted trajectory using MuJoCo kinematics and reduced dynamics."""

from collections import defaultdict
from math import cos
from math import pi
from math import sin
from pathlib import Path

from absl import app
from absl import flags
import mujoco as m
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

M = m.MjModel.from_xml_path('menagerie/dyna_taku/scene.xml')
D = m.MjData(M)
m.mj_resetDataKeyframe(M, D, 0)
m.mj_forward(M, D)
q = D.qpos


def ease(t, a, b):
  u = np.clip((t - a) / (b - a), 0, 1)
  return u * u * u * (10 + u * (-15 + 6 * u))


def mix(a, b, w):
  return (1 - w) * np.array(a) + w * np.array(b)


def turn(yaw):
  return np.array(
      [[cos(yaw), -sin(yaw), 0], [sin(yaw), cos(yaw), 0], [0, 0, 1]]
  )


def ik(k, pos, rot, alignment):
  """Fit one arm to a fingertip midpoint, biasing the wrist toward the grip axis."""
  j = 22 + k * 9
  site = 4 + k * 3
  seed = q[j : j + 7].copy()

  def err(a):
    q[j : j + 7] = a
    m.mj_kinematics(M, D)
    m.mj_camlight(M, D)
    m.mj_fwdPosition(M, D)
    wrist, u, v = D.site_xpos[site : site + 3]
    return np.r_[
        ((u + v) * 0.5 - pos) * 260,
        ((wrist - (u + v) * 0.5) @ rot - [-0.111, 0, 0.114]) * 23,
        ((v - u) @ rot)[[0, 2]] * alignment,
        (a - seed) * 0.64,
        a * 0.036,
    ]

  res = least_squares(
      err, seed, bounds=M.jnt_range[16 + 9 * k : 23 + 9 * k].T, max_nfev=22
  )
  q[j : j + 7] = res.x
  return np.linalg.norm(res.fun[:3]) / 260


q[22:29] = [0.10, -0.3, -0.2, -1.64, -0.18, 0.53, 0.25]
q[31:38] = [0.10, 0.3, 0.2, -1.64, 0.18, 0.53, -0.25]
SCENE = flags.DEFINE_enum(
    'scene',
    'warehouse',
    ['bath', 'rack', 'kit', 'warehouse'],
    'Scene to regenerate.',
)
OUTPUT = flags.DEFINE_string(
    'output', 'generated', 'Destination directory for regenerated motion.'
)


def wheel_angles(poses, wheels):
  frames = len(poses)
  for j, vel in enumerate(np.gradient(wheels, axis=0).transpose(1, 0, 2)):
    ang = np.unwrap(
        np.arctan2(vel[:, 1], vel[:, 0])
        - 2 * np.arctan2(poses[:, 6], poses[:, 3])
    )
    valid = np.linalg.norm(vel, axis=1) > 0.00005
    ang = np.interp(
        np.arange(frames), np.where(valid)[0], np.unwrap(ang[valid])
    )
    poses[:, 7 + 2 * j] = ang
    poses[:, 8 + 2 * j] = np.cumsum(np.linalg.norm(vel, axis=1)) / 0.0625
  return poses


def factory(name):
  poses = []
  wheels = []
  frames = {'rack': 120, 'kit': 144, 'warehouse': 168}[name]

  def rigid(pt, theta=0):
    return np.r_[pt, cos(theta / 2), 0, 0, sin(theta / 2)]

  cache = defaultdict(list)
  # MuJoCo slide with viscous resistance; the wrist goal pulls via compliant coupling.
  rail = m.MjModel.from_xml_string(
      '<mujoco><option timestep=".001"/><worldbody><body><joint type="slide"'
      ' axis="1 0 0" range="-.5 .0" damping="8" frictionloss="2"/><geom'
      ' type="box" size=".34 .23 .05" mass="9"/></body></worldbody></mujoco>'
  )
  slide = m.MjData(rail)

  def settle(kit):
    h = 0.011 if kit else 0.108
    geom = (
        'type="cylinder" size=".05 .011"'
        if kit
        else 'type="box" size=".146 .189 .108"'
    )
    floor = 0.767 if kit else 0.775
    world = m.MjModel.from_xml_string(
        '<mujoco><option timestep=".001"/><worldbody><geom type="plane"'
        f' size="1 1 .1" pos="0 0 {floor}"/><body pos="0 0'
        f' {floor+h+.007}"><freejoint/><geom {geom} mass="1" solref=".005'
        ' 1"/></body></worldbody></mujoco>'
    )
    d = m.MjData(world)
    z = []
    for i in range(30):
      z.append(d.qpos[2] - h)
      m.mj_step(world, d, nstep=42)
    return z

  kit = name == 'kit'
  heights = settle(kit)
  for i in range(frames):
    t = i / (frames - 1)
    if name == 'rack':
      reach = ease(t, 0, 0.30)
      pull = ease(t, 0.33, 0.85)
      for k in range(42):
        slide.qfrc_applied[0] = (
            6400 * (-pull * 0.456 - slide.qpos[0]) - 355 * slide.qvel[0]
        )
        m.mj_step(rail, slide)
      server = slide.qpos[0]
      cache['server'].append(rigid([server, 0, 0]))
      cache['rails'].append(rigid([server * 0.75, 0, 0]))
      pos = np.array(
          [-0.608 - 0.28 * (1 - reach) - 0.477 * pull, 0.38 * (1 - reach), 0]
      )
      yaw = -0.22 * (1 - reach)
      rot = turn(yaw)
      q[15:18] = [0.197, 0.52, -0.5]
      fingers = 0.034 - 0.023 * ease(t, 0.286, 0.343)
      targets = [
          mix(
              pos + rot @ [0.495, s * 0.28, 0.93],
              [server - 0.064, s * 0.215, 0.862],
              reach,
          )
          for s in [-1, 1]
      ]
      cam = [
          -0.31 - 0.2 * t,
          -2.94 + 0.55 * t,
          1.54,
          -0.585 - 0.14 * pull,
          0.0,
          0.872,
          40,
      ]
      if i >= 78:
        cam = [-1.55, -1.16, 1.68, -0.37, 0, 0.86, 54]
    else:
      reach = ease(t, 0, 0.196)
      lift = ease(t, 0.225, 0.362)
      travel = ease(t, 0.277 if kit else 0.228, 0.855)
      pivot = ease(t, 0.342, 0.797)
      lower = ease(t, 0.735, 0.875)
      release = ease(t, 0.866, 0.921)
      out = ease(t, 0.92, 1)
      yaw = -pi / 2 * pivot
      rot = turn(yaw)
      speed = 0 if kit else 0.221
      run = speed * (0.205 - t) * frames / 24
      end = np.array([-1.26, -1.76, 0]) if kit else np.array([-1.2, -2.35, 0])
      offset = 0.526 if kit else 0.585
      origin = np.array([-offset, 0.0, 0])
      pos = mix(origin, end + [0, offset, 0], travel)
      pos += np.array([
          -0.151 * (1 - reach) - 0.22 * sin(travel * pi),
          run * (1 - travel),
          0,
      ])
      if kit:
        pos[1] += 0.25 * (1 - ease(t, 0, 0.119))
      q[15:18] = [0.207, 0.52, -0.5] if kit else [0.136, 0.415, -0.47]
      fingers = 0.034 - (0.0097 if kit else 0.0216) * (
          ease(t, 0.18, 0.227) - release
      )
      start_z = 0.767 if kit else 0.776
      final = 0.767 if kit else 0.775
      z = (
          start_z
          + (0.086 if kit else 0.102) * lift
          - (start_z + (0.086 if kit else 0.102) - final - 0.007) * lower
      )
      targets = []
      obj_z = (
          heights[min(29, i - round((frames - 1) * 0.882))] if t >= 0.882 else z
      )
      for side, g in [(-1, 'leftpart'), (1, 'rightpart')]:
        span = (0.275 - 0.107 * ease(t, 0.34, 0.77)) if kit else 0.218
        local = np.array([
            offset - (0.008 if kit else 0.045) * sin(travel * pi),
            side * span,
            z,
        ])
        p = pos + rot @ local
        if kit:
          cache[g].append(
              rigid(
                  [0, side * 0.275, start_z] if t < 0.205 else [*p[:2], obj_z],
                  yaw,
              )
          )
        targets.append(
            p
            + rot
            @ [
                -0.076 * (1 - reach) - 0.021 * out,
                side
                * (
                    (0.016 if kit else 0.029)
                    * (1 - ease(t, 0, 0.102 if kit else 0.135))
                    + 0.03 * out
                ),
                (0.071 if kit else 0.24) + 0.075 * (1 - reach) + 0.077 * out,
            ]
        )
      if not kit:
        cache['parcel'].append(
            rigid(
                [0, run, start_z]
                if t < 0.205
                else [*(pos + rot @ [local[0], 0, 0])[:2], obj_z],
                yaw,
            )
        )
        cache['next'].append(rigid([0, run + 1.18, start_z]))
      if kit:
        cam = [
            1.27,
            -2.66 - 0.23 * t,
            2.04,
            *(pos + 0.32 * rot[:, 0])[:2],
            0.85,
            39 + 5 * t,
        ]
        if t > 0.641:
          cam = [-1.45, -2.82, 1.78, -1.26, -1.68, 0.872, 48 + 13 * t]
      else:
        cam = [
            1.45 - 0.66 * t,
            -1.87 - 2.25 * t,
            1.78,
            *(pos + 0.297 * rot[:, 0])[:2],
            0.85,
            36,
        ]
    q[:3] = pos
    q[3:7] = rigid(pos, yaw)[3:]
    q[19] = -0.17 * sin(t * 2 * pi)
    q[20] = 0.409
    q[29:31] = q[38:40] = [-fingers, fingers]
    err = [
        ik(k, tar, rot, {'kit': 90, 'warehouse': 320, 'rack': 65}[name])
        for k, tar in enumerate(targets)
    ]
    m.mj_forward(M, D)
    if i % 24 == 0 or max(err) > 0.003 or D.ncon > 4:
      print(i, np.round(np.array(err) * 1000, 1), D.ncon, flush=True)
    poses.append(q.copy())
    wheels.append(D.xanchor[1:9:2, :2].copy())
    cache['cam'].append(cam)
  poses = np.array(poses)
  cache['q'] = wheel_angles(poses, wheels)
  start, end = {'kit': (5, 137), 'warehouse': (12, 168), 'rack': (0, 120)}[name]
  return {key: np.asarray(rows)[start:end] for key, rows in cache.items()}


def bathroom():
  poses = []
  wheels = []
  hinges = []
  tips = []
  heads = []
  for i in range(288):
    t = i / 24
    enter = ease(t, -0.75, 2.83)
    openlid = ease(t, 2.93, 5.13)
    reach = ease(t, 1.16, 2.75)
    lean = ease(t, 3.2, 5.0)
    retreat = ease(t, 5.29, 6.95)
    swing = ease(t, 5.2, 8.8) - 0.86 * ease(t, 8.8, 12.05)
    yaw = 0.02 + 0.78 * swing + 0.42 * (1 - enter)
    rot = turn(yaw)
    pos = np.array([
        -0.80 + 0.135 * lean - 0.057 * retreat - 0.84 * (1 - enter),
        -0.072 - 0.72 * (1 - enter) - 0.475 * swing + 0.285 * retreat,
        0.0,
    ])
    q[:3] = pos
    q[3:7] = [cos(0.5 * yaw), 0, 0, sin(0.5 * yaw)]
    angle = 1.65 * openlid
    hinges.append(angle)
    q[15:18] = (
        mix([0.13, 0.55, -0.51], [0.402, 0.68, -0.55], reach)
        + lean * np.array([0.003, 0.07, -0.12])
        + retreat * np.array([-0.065, -0.05, 0.087])
    )
    q[19] = 0.18 - 0.47 * ease(t, 5.16, 7) + 0.12 * cos(t * 3) * retreat
    q[20] = 0.30 + 0.19 * reach
    pinch = ease(t, 2.62, 2.93) - ease(t, 5.08, 5.38)
    q[38:40] = [-0.034 + 0.021 * pinch, 0.034 - 0.021 * pinch]
    q[29:31] = [-0.014, 0.014]
    lug = np.array(
        [0.214 - 0.352 * cos(angle), 0.201, 0.46 + 0.352 * sin(angle)]
    )
    left = mix(pos + rot @ [0.49, 0.301, 0.78], lug, reach) + np.array(
        [0, 0, 0.086 * (ease(t, 1.24, 2.18) - ease(t, 2.18, 2.68))]
    )
    left = mix(left, pos + rot @ [0.46, 0.31, 0.795], retreat) + np.array(
        [-0.077 * (ease(t, 5.30, 5.87) - ease(t, 5.98, 6.95)), 0, 0]
    )
    phase = pi * 2 * (t - 7.0) * 0.78 - pi * 0.5
    clean = ease(t, 5.02, 7.04)
    head = mix(
        pos + rot @ [0.555, -0.39, 0.477],
        [
            0.093 * cos(phase) - 0.001,
            0.063 * sin(phase),
            0.337 + 0.008 * sin(phase * 2),
        ],
        clean,
    )
    head[2] += 0.146 * (
        ease(t, 4.6, 5.88) - ease(t, 6.05, 7.22)
    ) + 0.147 * ease(t, 11.1, 12)
    grip = head + rot @ [-0.067, -0.019, 0.357]
    e1 = ik(0, grip, rot, 65)
    e2 = ik(1, left, rot, 65)
    m.mj_forward(M, D)
    actual = D.site_xpos[5:7].mean(0).copy()
    heads.append(head)
    tips.append(actual)
    if i % 24 == 0 or max(e1, e2) > 0.005 or D.ncon > 4:
      print(
          i,
          round(e1 * 1000, 1),
          round(e2 * 1000, 1),
          [
              (
                  M.body(M.geom_bodyid[c.geom1]).name,
                  M.body(M.geom_bodyid[c.geom2]).name,
                  round(c.dist, 3),
              )
              for c in D.contact
              if c.dist < -0.0005
          ][:2],
          flush=True,
      )
    poses.append(q.copy())
    wheels.append(D.xanchor[1:9:2, :2].copy())
  poses = np.array(poses)
  poses = wheel_angles(poses, wheels)

  def quat(rot):
    return rot.as_quat()[[3, 0, 1, 2]]

  lid = []
  brush = []
  cam = []
  for i in range(len(poses)):
    head = heads[i]
    tip = tips[i]
    v = tip - head
    v /= np.linalg.norm(v)
    brush.append(np.r_[head, quat(R.align_vectors(v, [0, 0, 1])[0])])
    lid.append(np.r_[[0.214, 0, 0.46], quat(R.from_euler('y', hinges[i]))])
    t = i / 24
    if i < 127:
      cam.append([
          0.36,
          -3.28 + 0.13 * t,
          1.66,
          -0.94 + 0.137 * t,
          -0.23 + 0.042 * t,
          0.75,
          36 + 1.2 * t,
      ])
    elif i < 217:
      cam.append([0.30, -2.66, 2.06, -0.38, -0.12, 0.71, 34])
    else:
      cam.append([-0.50, -0.72, 1.46, -0.025, 0, 0.47, 52])
  frames = np.rint(np.linspace(0, 287, 168)).astype(int)[:156]
  return {
      key: np.asarray(rows)[frames]
      for key, rows in dict(q=poses, lid=lid, brush=brush, cam=cam).items()
  }


def main(argv):
  del argv
  name = SCENE.value
  data = bathroom() if name == 'bath' else factory(name)
  directory = Path(OUTPUT.value)
  directory.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(directory / f'{name}.npz', **data)


if __name__ == '__main__':
  app.run(main)
