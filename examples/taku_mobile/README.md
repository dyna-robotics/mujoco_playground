# Taku in motion

**MuJoCo simulation and scripted replay · Offline rendering in Blender Cycles**

These examples come from Dyna Robotics. They use the public Taku model in
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/dyna_taku).
The five environments, trajectories and film are specific to this fork.
The examples illustrate coordinated motion. They do not measure policy
performance, cleaning effectiveness or real deployment success.

## Run contact dynamics

From the repository root, use Git and uv to run either transfer with free
payloads in MuJoCo. Drop `--check` for the interactive viewer.

```bash
bash examples/taku_mobile/run.sh --scene=warehouse --physics --check
bash examples/taku_mobile/run.sh --scene=kit --physics --check
```

In this mode, the robot follows prescribed joint positions and velocities.
MuJoCo integrates two 650 g cartons on driven rollers or two 180 g parts
between fixtures at 960 Hz. Only the initial object poses and initial belt
speed are prescribed. Gravity, collision and friction determine whether
the grippers lift, carry and release each payload. No weld or target force
holds the payload. The viewer repeats the motion and resets on each loop.

The motion source uses high joint armature and a small extra jaw closure
for pad compression. Mass, friction and compliance are illustrative.
The reported impulse sums normal loads across finger contacts. It is
not a calibrated grip-force measurement. Base traction, actuator limits
and robot response to contact are outside this example.

The check requires at least 70 mm of lift, measurable gripper contact,
release, final position within 10 mm of the target and no more than
4 mm of sampled payload penetration. It repeats the motion with open
jaws and checks for unintended lift. This mode supports only `warehouse`
and `kit`. The other scenes use the replay mechanisms described below.
The small rooms in the social video are separate Blender concept shots.

## Play a scene

From the root of the Dyna fork, with Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed on macOS or Linux, run

```bash
bash examples/taku_mobile/run.sh --scene=warehouse
```

The launcher fetches the pinned robot model into this example directory on first
use and starts a looping native viewer. Close the window to stop. No GPU
training environment, hardware SDK, Blender or video download is needed.

| Scene | What to watch |
| --- | --- |
| `warehouse` | Follow a moving carton, grasp its two tabs, turn through 90 degrees and lower it onto a pallet. |
| `kit` | Lift two parts, rotate the base and narrow the spacing between grippers to match a second fixture. |
| `rack` | Push a server tray home, brace it with the left hand and seat the cable connector with the right. |
| `bath` | Approach with a brush, lift the lid with the other hand and reposition around the bowl while brushing. |
| `laundry` | Pull a towel out of a washer, carry it to a dryer and feed it into the drum. |

The first laundry run uses curl to download the [48 MiB replay kit](https://github.com/dyna-robotics/mujoco_playground/releases/tag/taku-v1.3.0).
It verifies the archive by SHA-256 and caches two arrays and a texture in
`towel_data_v13/`. The native replay uses the original white Taku. The film
shows the release and withdrawal in one continuous shot.

For a coding agent, paste the following request.

```text
Use the Dyna Robotics mujoco_playground fork. Read examples/taku_mobile/README.md.
Run all five headless checks from the repo root. Report any overlaps in mm.
If a display is available, launch the warehouse replay with run.sh.
Use simulation only. Leave tracked files unchanged.
```

## Check motion without a window

```bash
for scene in warehouse kit rack bath laundry; do
  bash examples/taku_mobile/run.sh --scene="$scene" --check || exit 1
done
```

For the four rigid scenes, the check calls MuJoCo forward kinematics and collision detection at each
recorded frame. It reports signed distances (negative means overlap) and
the lateral displacement of the steering pivots relative to wheel headings.
The regression thresholds are 4 mm overlap and 8 mm lateral travel per frame.
They are example-specific tolerances, not safety limits. Sampling can miss
events between frames. Wheel pivot travel is an approximation of slip.

The rigid replay checks also flag wrist joint jumps over 10 degrees per
frame. In the rack scene, the scripted plug must follow the socket axis
during final approach and finish within 1 mm of the seating target. The
laundry check instead tests sampled towel vertices against both door
envelopes with a 3 mm clearance threshold. It checks robot contact with the dryer body at eight samples per frame during loading and verifies that the towel stays inside the drum envelope from frame 380 onward.

## What drives the motion

The following describes the default replays without `--physics`.

- The 45 × 28.75 cm hand towel uses a separate position-based solver with
  gravity, self-contact, a rounded gasket and approximate drum friction.
  The initial pinch is staged. Two patches follow the scripted fingertips
  until release. The rest of the towel moves without a feed force.
  The replay uses cached vertices and does not solve grasp forces.

- `generate.py` fits arm poses by bounded inverse kinematics. Base motion,
  wheel steering, finger closure, lid rotation and brush strokes are scripted.
  The objects follow prescribed grasps. Grip forces, balance and traction
  are not solved in a coupled robot simulation.
- The arm solver biases the wrists toward neutral and penalizes abrupt changes
  between frames. The torso leans into the reach. The grippers align before
  closing and the arms share the lift.
- The rack cable uses 36 links along a prescribed curved path from a fixed
  overhead anchor to the plug. Its motion is illustrative. There is no
  elastic cable solver, latch model or insertion-force feedback.
- The server slide uses a separate one-dimensional MuJoCo model with damping,
  friction and a spring target. After release, the parts and carton use vertical
  settling trajectories from separate MuJoCo drop tests on a plane.
- `replay.py` applies the cached poses at 24 fps. It uses `mj_forward`, so
  dragging an object will not change the next recorded pose. The bowl uses
  convex sectors. Bristles are rigid proxies and water is decorative.
  The largest sampled overlap was about 3.2 mm at a brush tip.
- `geometry.py` supplies both renderers. Cycles adds materials, lighting,
  rounded edges and lettering. The native viewer uses simpler shading.
  The video includes a separate model introduction, captions, music and cuts.

## Regenerate poses

Run the launcher once to fetch the model, then use these commands from the
repository root. Replace `kit` with another scene name as needed.

```bash
cd examples/taku_mobile
uv run --no-project --python 3.11 --with mujoco==3.14.0 --with scipy python generate.py --scene=kit
```

This generator covers `warehouse`, `kit`, `rack` and `bath`. For the towel
solver and rendering scripts, see the `towel/` directory in the linked
laundry kit. To render the plain robot as in the film, omit the
`sim.wardrobe.dress(spec, name)` call in `towel/dressed/render.py`.

The new file is in `generated/kit.npz`. The player and renderer load the
bundled archives next to their source files. Each archive contains numeric
arrays for the 40 robot positions, the camera, and the position and scalar-first
quaternion of each moving prop. The ordering is tied to the pinned model.

## Render with Blender Cycles

In `examples/taku_mobile`, after running the launcher once, get the shared
[CC0 Poly Haven textures](https://polyhaven.com/license) from our earlier
[laundry release](https://github.com/dyna-robotics/mujoco_playground/releases/tag/taku-v1.3.0).
The following commands extract only the material maps and render the first frame.

```bash
curl -fL https://github.com/dyna-robotics/mujoco_playground/releases/download/taku-v1.3.0/Taku-Towel-v1.3.zip -o Taku-Towel-v1.3.zip
unzip -j -n Taku-Towel-v1.3.zip 'towel/finishes/*.jpg' -d finishes
uv run --no-project --python 3.11 --with bpy==4.5.3 --with mujoco==3.14.0 python render.py kit 0
```

Omit the trailing `0` for all frames. The renderer writes to `frames/kit`
and reuses existing images. Move that directory aside before changing settings.
The defaults match the social cut. Use `SPP=12 PCT=100` for higher quality.
The renderer uses Metal when available and otherwise uses CPU rendering.
The material maps come from [concrete floor](https://polyhaven.com/a/concrete_floor_02),
[plaster](https://polyhaven.com/a/plastered_wall_02) and
[wood](https://polyhaven.com/a/wood_table_001).

To encode a silent scene with FFmpeg, run

```bash
ffmpeg -framerate 24 -i frames/kit/%04d.png -c:v libx264 -pix_fmt yuv420p -movflags +faststart kit.mp4
```
