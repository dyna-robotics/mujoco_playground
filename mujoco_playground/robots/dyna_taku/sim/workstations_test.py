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

"""Check workbench keyframes, object contacts and carton motion."""

from absl.testing import absltest
import mujoco
from mujoco_playground.robots.dyna_taku.sim import constant
from mujoco_playground.robots.dyna_taku.sim import workstations
import numpy as np


class WorkstationsTest(absltest.TestCase):

  def test_settle(self):
    for layout in workstations.LAYOUTS:
      with self.subTest(layout=layout):
        model = workstations.workstation(layout).compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        self.assertEqual(
            tuple(model.actuator(i).name for i in range(model.nu)),
            constant.ACTUATORS,
        )
        mujoco.mj_forward(model, data)
        start = np.array([data.body(f"item_{i}").xpos for i in range(3)])
        if layout == "packing":
          data.joint("crease").qpos[0] = -np.pi / 2
        mujoco.mj_step(model, data, nstep=350)
        self.assertTrue(np.isfinite(data.qpos).all())
        for i in range(3):
          item = data.body(f"item_{i}")
          np.testing.assert_allclose(item.xpos, start[i], atol=0.003)
          self.assertTrue(
              any(item.id in model.geom_bodyid[c.geom] for c in data.contact)
          )
        if layout == "packing":
          self.assertLess(data.joint("crease").qpos[0], -1.5)

  def test_unknown_layout(self):
    with self.assertRaises(ValueError):
      workstations.workstation("unknown")


if __name__ == "__main__":
  absltest.main()
