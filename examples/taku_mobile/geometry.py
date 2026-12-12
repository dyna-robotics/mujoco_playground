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

"""Shared geometry for the MuJoCo replays and Cycles renderer. All dimensions in metres."""

from math import cos
from math import pi
from math import sin


def layout(name, add):
  def box(p, s, m, r=0.004, g='world', rot=(0, 0, 0)):
    add(g, 'box', p, s, m, r, rot)

  def cyl(p, r, h, m, g='world', rot=(0, 0, 0)):
    add(g, 'cyl', p, [r, h, 0], m, 0, rot)

  def oval(p, s, m='ceramic', g='world'):
    add(g, 'oval', p, s, m)

  def label(p, s, r, m, g='world', rot=(pi / 2, 0, 0)):
    add(g, 'text', p, s, m, r, rot)

  box((0, 0, -0.04), (6, 6, 0.039), 'stone')
  if name == 'bath':
    for i in range(-7, 4):
      for j in range(-6, 6):
        box((i * 0.56, j * 0.56, -0.008), (0.279, 0.279, 0.008), 'stone', 0.001)
    box((0.55, 0, 1.5), (0.05, 4, 1.5), 'plaster')
    box((-1, 1.78, 1.5), (2, 0.05, 1.5), 'plaster')
    for i in range(-10, 10):
      for j in range(7):
        box(
            (0.486, i * 0.22, 0.2 + j * 0.4),
            (0.012, 0.108, 0.198),
            'sea',
            0.003,
        )
    box((0.451, 0, 1.06), (0.018, 0.121, 0.075), 'metal')
    for j in [-1, 1]:
      cyl(
          (0.43, 0.049 * j, 1.06),
          0.033 if j == 1 else 0.023,
          0.005,
          'polish',
          rot=(0, pi / 2, 0),
      )
    for j in range(17):
      box((-2.1 + j * 0.16, 1.70, 1.29), (0.077, 0.03, 1.29), 'wood', 0.004)
    box((-0.6, 1.33, 0.52), (0.65, 0.31, 0.24), 'wood', 0.021)
    box((-0.6, 1.33, 0.786), (0.67, 0.33, 0.03), 'ceramic', 0.009)
    cyl((-0.52, 1.32, 0.84), 0.204, 0.06, 'ceramic')
    box((0.307, 0, 0.29), (0.157, 0.167, 0.13), 'ceramic', 0.055)
    oval(
        (0, 0, 0),
        [
            (0.001, 0.001, 0.135),
            (0.114, 0.097, 0.136),
            (0.174, 0.135, 0.173),
            (0.213, 0.172, 0.23),
            (0.237, 0.193, 0.354),
            (0.238, 0.194, 0.39),
            (0.233, 0.19, 0.403),
            (0.179, 0.142, 0.404),
            (0.169, 0.135, 0.393),
            (0.153, 0.122, 0.316),
            (0.11, 0.085, 0.24),
            (0.06, 0.05, 0.222),
            (0.001, 0.001, 0.222),
        ],
    )
    oval(
        (0, 0, 0),
        [
            (0.224, 0.183, 0.411),
            (0.231, 0.188, 0.416),
            (0.23, 0.187, 0.429),
            (0.221, 0.178, 0.436),
            (0.173, 0.138, 0.436),
            (0.166, 0.131, 0.427),
            (0.166, 0.131, 0.417),
            (0.176, 0.138, 0.41),
            (0.224, 0.183, 0.411),
        ],
    )
    oval((0, 0, 0.254), [(0.117, 0.091, 0), (0.001, 0.001, 0)], 'water')
    for j in (-1, 1):
      cyl((0.214, 0.132 * j, 0.46), 0.012, 0.031, 'polish', rot=(pi / 2, 0, 0))
    oval(
        (-0.214, 0, 0),
        [
            (0.001, 0.001, -0.012),
            (0.223, 0.18, -0.012),
            (0.233, 0.19, -0.008),
            (0.234, 0.19, 0.006),
            (0.228, 0.184, 0.013),
            (0.14, 0.111, 0.016),
            (0.001, 0.001, 0.017),
        ],
        'ceramic',
        'lid',
    )
    box((-0.323, 0.162, 0), (0.011, 0.041, 0.006), 'metal', 0.006, 'lid')
    box((-0.335, 0.201, 0), (0.017, 0.008, 0.006), 'metal', 0.003, 'lid')
    cyl((-0.352, 0.201, 0), 0.012, 0.021, 'teal', 'lid')
    cyl((0, 0, 0.182), 0.009, 0.178, 'metal', 'brush')
    cyl((0, 0, 0.336), 0.014, 0.055, 'teal', 'brush')
    cyl((0, 0, 0.274), 0.015, 0.006, 'polish', 'brush')
    add('brush', 'ball', (0, 0, 0), (0.045, 0.045, 0.052), 'teal')
    for n in range(8):
      for k in range(22):
        a = 2 * pi * (k + 0.5 * (n % 2)) / 22
        cyl(
            (0.042 * cos(a), 0.042 * sin(a), 0.009 * (n - 3.5)),
            0.0032,
            0.007,
            'teal' if n % 3 else 'white',
            'brush',
            (0, pi / 2, a),
        )
    box((-0.55, 1.646, 1.56), (0.49, 0.024, 0.49), 'metal', 0.023)
    box((-0.55, 1.616, 1.56), (0.475, 0.012, 0.475), 'polish', 0.018)
    cyl((-0.515, 1.55, 0.964), 0.022, 0.148, 'metal')
    cyl((-0.515, 1.458, 1.092), 0.021, 0.11, 'metal', rot=(pi / 2, 0, 0))
    for k in range(3):
      box(
          (-0.996, 1.26, 0.847 + 0.054 * k),
          (0.128, 0.127, 0.026),
          'white',
          0.021,
      )
    cyl((-0.06, 1.23, 0.942), 0.042, 0.105, 'amber')
    cyl((-0.06, 1.23, 1.061), 0.022, 0.019, 'metal')
    box((-0.069, 1.23, 1.084), (0.032, 0.012, 0.005), 'metal')
    cyl((0.374, -0.62, 0.712), 0.02, 0.119, 'metal', rot=(pi / 2, 0, 0))
    cyl((0.374, -0.62, 0.712), 0.065, 0.058, 'white', rot=(pi / 2, 0, 0))
    box((0.417, -0.723, 0.712), (0.064, 0.01, 0.025), 'metal')
    return
  for i in range(-6, 5):
    for j in range(-5, 5):
      box((i * 0.75, j * 0.75, -0.008), (0.374, 0.374, 0.008), 'stone', 0.0009)
  box((-3.99, 0, 2), (0.06, 6, 2), 'plaster')
  box((0, 3.46, 2), (5, 0.05, 2), 'plaster')
  if name == 'rack':
    for j in range(-3, 4):
      y = j * 0.624
      box((0.778, y, 1.065), (0.086, 0.31, 1.06), 'slate', 0.009)
      for side in [-1, 1]:
        box((0.006, y + side * 0.292, 1.061), (0.026, 0.019, 1.058), 'trim')
      for k in range(16):
        z = 0.13 + k * 0.122
        if j == 0 and k == 6:
          continue
        box((-0.006, y, z), (0.019, 0.26, 0.058), 'ink')
        for h in [-1, 1]:
          box((-0.028, y + 0.231 * h, z), (0.009, 0.017, 0.051), 'metal', 0.003)
        for column in range(4):
          u = y - 0.151 + 0.101 * column
          box((-0.028, u, z), (0.005, 0.047, 0.04), 'slate', 0.002)
          box((-0.035, u, z + 0.008), (0.002, 0.04, 0.019), 'trim')
          box(
              (-0.036, u + 0.03, z - 0.023),
              (0.002, 0.004, 0.002),
              'sky' if (column + k + j) % 4 else 'gold',
          )
      label(
          (-0.033, y, 2.046),
          f'RACK   {j+12}',
          0.045,
          'white',
          rot=(pi / 2, 0, -pi / 2),
      )
    for s in [-1, 1]:
      box((0.129, s * 0.267, 0.86), (0.11, 0.009, 0.022), 'metal')
      box(
          (0.149, s * 0.247, 0.86),
          (0.177, 0.009, 0.014),
          'metal',
          0.003,
          'rails',
      )
      box(
          (0.021, s * 0.227, 0.86),
          (0.03, 0.009, 0.04),
          'metal',
          0.003,
          'server',
      )
      cyl((-0.064, 0.215 * s, 0.862), 0.011, 0.047, 'polish', 'server')
      for dz in [-0.042, 0.042]:
        box(
            (-0.036, 0.215 * s, 0.862 + dz),
            (0.03, 0.009, 0.006),
            'metal',
            0.003,
            'server',
        )
    box((0.331, 0, 0.862), (0.34, 0.233, 0.05), 'metal', 0.003, 'server')
    box((-0.012, 0, 0.862), (0.005, 0.2, 0.046), 'ink', 0.003, 'server')
    for k in range(14):
      box(
          (-0.019, -0.18 + k * 0.027, 0.862),
          (0.003, 0.009, 0.034),
          'slate',
          0.002,
          'server',
      )
    for j in range(4):
      box(
          (0.217, 0.145 - j * 0.097, 0.913),
          (0.106, 0.037, 0.001),
          'slate',
          0.0005,
          'server',
      )
      for k in range(11):
        box(
            (0.125 + k * 0.018, 0.145 - j * 0.097, 0.915),
            (0.002, 0.035, 0.001),
            'trim',
            0.0002,
            'server',
        )
      box(
          (-0.022, 0.14 - 0.095 * j, 0.863),
          (0.002, 0.004, 0.004),
          'sky',
          0.001,
          'server',
      )
    # The tongue slides between four independent walls, leaving the socket open.
    for side in (-1, 1):
      box(
          (-0.039, -0.068 + side * 0.019, 0.862),
          (0.016, 0.004, 0.019),
          'metal',
          0.001,
          'server',
      )
      box(
          (-0.039, -0.068, 0.862 + side * 0.015),
          (0.016, 0.015, 0.004),
          'metal',
          0.001,
          'server',
      )
    box((0, 0, 0), (0.025, 0.013, 0.013), 'teal', 0.003, 'plug')
    box((0.031, 0, 0), (0.007, 0.017, 0.015), 'trim', 0.002, 'plug')
    box((0.054, 0, 0), (0.016, 0.012, 0.008), 'metal', 0.001, 'plug')
    box((0.019, -0.031, 0), (0.005, 0.029, 0.006), 'teal', 0.003, 'plug')
    box((-0.105, -0.565, 1.923), (0.084, 0.042, 0.025), 'slate', 0.005)
    cyl((-0.153, -0.565, 1.886), 0.013, 0.016, 'teal')
    for i in range(36):
      cyl((0, 0, 0), 0.006, 0.0165, 'teal', f'cable_{i}')
    for y in (-1, 1):
      box((-0.44, y * 0.75, 0.0006), (0.024, 0.724, 0.0005), 'gold')
      box((-1.59, y * 0.75, 0.0006), (0.024, 0.724, 0.0005), 'gold')
    return
  for k in range(4):
    y = 2.76
    for x in [-3.4, -1.95, -0.5, 0.95, 2.4]:
      box((x, y, k * 0.57 + 0.16), (0.722, 0.40, 0.039), 'gold')
      box((x - 0.69, y - 0.375, 1.2), (0.038, 0.038, 1.2), 'slate')
      for j in range(3):
        xx = x - 0.43 + j * 0.446
        h = 0.14 + 0.03 * ((k + j) % 3)
        box((xx, y, k * 0.57 + 0.20 + h), (0.204, 0.269, h), 'paper')
        box((xx, y - 0.27, k * 0.57 + 0.20 + h), (0.024, 0.001, h), 'tape')
        box(
            (xx + 0.094, y - 0.271, k * 0.57 + 0.22 + h),
            (0.052, 0.001, 0.031),
            'white',
        )
  for x in [-1.96, 0.049]:
    box((x, 0, 0.0004), (0.022, 2.3, 0.0004), 'gold')
    for j in range(13):
      box((x + 0.052, -1.81 + j * 0.31, 0.0004), (0.014, 0.075, 0.0004), 'gold')
  kit = name == 'kit'

  def stand(x, y, w, d):
    box((x, y, 0.69), (w, d, 0.041), 'slate', 0.009)
    for s in [-1, 1]:
      for t in [-1, 1]:
        box(
            (x + s * (w - 0.052), y + t * (d - 0.052), 0.334),
            (0.026, 0.026, 0.326),
            'metal',
        )
        cyl(
            (x + s * (w - 0.052), y + t * (d - 0.052), 0.015),
            0.036,
            0.015,
            'trim',
        )

  if kit:
    stand(0.075, 0, 0.254, 0.55)
    stand(-1.26, -1.786, 0.61, 0.24)
    for x, y, u, v in [(0.075, 0, 0.252, 0.55), (-1.26, -1.786, 0.61, 0.24)]:
      box((x, y, 0.736), (u, v, 0.005), 'metal')
      for i in range(7):
        for j in range(5):
          cyl(
              (x + u * (i - 3) * 0.3, y + v * (j - 2) * 0.43, 0.7413),
              0.006,
              0.0005,
              'trim',
          )
    for side, g, c in [(-1, 'leftpart', 'gold'), (1, 'rightpart', 'teal')]:
      for x, y in [(0, side * 0.275), (-1.26 + 0.168 * side, -1.76)]:
        box((x, y, 0.754), (0.082, 0.083, 0.013), 'slate')
        for i in [-1, 1]:
          for j in [-1, 1]:
            cyl((x + i * 0.051, y + j * 0.051, 0.781), 0.012, 0.026, c)
      for z, r, h, mat in [
          (0.011, 0.05, 0.011, 'metal'),
          (0.034, 0.037, 0.012, c),
          (0.075, 0.023, 0.029, 'metal'),
          (0.108, 0.022, 0.005, c),
      ]:
        cyl((0, 0, z), r, h, mat, g)
      for i in range(8):
        cyl(
            (0.042 * cos(i * pi / 4), 0.042 * sin(i * pi / 4), 0.0221),
            0.003,
            0.0003,
            'trim',
            g,
        )
    return
  stand(0.03, 0.17, 0.264, 1.73)
  stand(-1.2, -2.35, 0.51, 0.331)
  for j in range(47):
    cyl(
        (0.03, -1.51 + j * 0.073, 0.7418),
        0.034,
        0.238,
        'metal',
        'world',
        (0, pi / 2, 0),
    )
  for s in [-1, 1]:
    box((0.03 + s * 0.249, 0.17, 0.745), (0.016, 1.73, 0.038), 'slate')
    box((0.03 + s * 0.25, 0.17, 0.777), (0.017, 1.73, 0.006), 'gold')
  for j in range(8):
    box((-1.66 + 0.13 * j, -2.35, 0.753), (0.059, 0.328, 0.022), 'wood')
  for g in ['parcel', 'next']:
    box((0, 0, 0.108), (0.146, 0.189, 0.108), 'paper', 0.005, g)
    box((0, 0, 0.2162), (0.025, 0.188, 0.0006), 'tape', 0.0003, g)
    box((-0.1462, 0, 0.11), (0.0006, 0.041, 0.056), 'white', 0.0002, g)
    for k in range(12):
      box(
          (-0.147, 0, 0.07 + k * 0.005),
          (0.0003, 0.026, 0.0007 + 0.0003 * (k % 3)),
          'ink',
          0.0001,
          g,
      )
    label((0, -0.1895, 0.10), 'DYNA', 0.046, 'ink', g)
    for s in [-1, 1]:
      box((0, s * 0.209, 0.176), (0.045, 0.02, 0.009), 'slate', 0.003, g)
      box((0, s * 0.218, 0.219), (0.035, 0.012, 0.05), 'teal', 0.005, g)
