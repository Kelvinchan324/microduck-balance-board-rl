<div align="center">

# Microduck Balance Board Lab — MuJoCo Warp RL & Hardware Bring-Up

*Training a 15-DOF bipedal robot to balance on a seesaw and rola-bola from simulation to real hardware.*

[![SIMULATION](https://img.shields.io/badge/MUJOCO%20WARP-MJLAB%20%2B%20RSL__RL-0EA5E9?style=for-the-badge&logo=nvidia&logoColor=white)](sim/scene_seesaw.xml)
[![HARDWARE](https://img.shields.io/badge/HARDWARE-RADXA%20ZERO%203W%20%C2%B7%20HD--1910-7C3AED?style=for-the-badge&logo=raspberrypi&logoColor=white)](#quick-start-and-hardware-notes)
<br/>
[![ONNX POLICIES](https://img.shields.io/badge/ONNX%20MODELS-65D%20%E2%86%92%2015D-10B981?style=for-the-badge&logo=onnx&logoColor=white)](models/)
[![TRAINING GUIDE](https://img.shields.io/badge/TRAINING%20GUIDE-WINDOWS%20RTX%205060%20Ti-EF4444?style=for-the-badge&logo=python&logoColor=white)](docs/TRAINING_GUIDE.md)
[![CURRICULUM PLAN](https://img.shields.io/badge/ROADMAP-L0%20%E2%86%92%20L2%20%E2%86%92%20REAL2SIM-F59E0B?style=for-the-badge)](docs/microduck_rolabola_plan.md)

</div>

---

This repository stores the custom seesaw MJCF scene, asymmetric Actor-Critic RL task configuration, exported 65D-to-15D ONNX policies, media logs, and real-hardware bring-up documentation built on top of [`pollen-robotics/microduck_rl`](https://github.com/pollen-robotics/microduck_rl).

## Simulation gallery (L0 fixed-roller pitch seesaw)

| `l0_v1` — Frozen legs (~2 s balance) | `l0_v2` — Classic Reward Hacking | `l0_v3` — Viewer spawn-height debug |
| :---: | :---: | :---: |
| <img src="media/l0_v1_preview.gif" width="260" alt="l0_v1 rollout" /> | <img src="media/l0_v2_reward_hacking.png" width="260" alt="l0_v2 reward hacking" /> | <img src="media/l0_v3_debug_preview.gif" width="260" alt="l0_v3 spawn debug" /> |
| High `FEET_ON_BOARD` + low damping froze legs in place ([Full MP4](media/l0_v1_frozen_legs.mp4)) | Jumped off the board onto the floor (`z=0.12 > min_z=0.10`) to farm `upright` | Caught hardcoded `z=0.125` in `infer_policy.py`; fixed to `z=0.172` ([Full MP4](media/l0_v3_spawn_bug_debug.mp4)) |

## Hardware calibration gallery (`duck-50e3` replica)

| Before calibration (backward pitch bias) | On 3D-printed `zero-stand` (before align) | Aligned mechanical `0 deg` pose |
| :---: | :---: | :---: |
| <img src="media/standing_before_calibration.jpg" width="240" alt="Standing before calibration" /> | <img src="media/zero_stand_unaligned.jpg" width="240" alt="Zero-stand unaligned" /> | <img src="media/zero_stand_aligned.jpg" width="240" alt="Zero-stand aligned" /> |
| Head pitched ~20-25 deg upward, shifting CoM over heel edge | Unaligned head and bent leg pose on `zero-stand` fixture | Head flat on front pillar, neck/legs square, feet flush in cutouts |

## Layout

| Path | Role |
| --- | --- |
| [`sim/seesaw.xml`](sim/seesaw.xml) | L0 fixed-roller pitch seesaw MJCF (4 cm fulcrum, 22 x 16 x 1 cm board, box inertia, friction 1.0) |
| [`sim/scene_seesaw.xml`](sim/scene_seesaw.xml) | Standalone MuJoCo viewer scene combining Microduck + seesaw + floor |
| [`tasks/microduck_balance_board_env_cfg.py`](tasks/microduck_balance_board_env_cfg.py) | Asymmetric Actor-Critic task (`Mjlab-BalanceBoard-L0-MicroDuck`) with `YOUR TUNING ZONE` |
| [`models/walk_600.onnx`](models/walk_600.onnx) | 600-iteration flat-ground walking baseline (65D obs -> 15D actions) |
| [`models/balance_board_l0_v3.onnx`](models/balance_board_l0_v3.onnx) | L0 seesaw balancing policy (65D obs -> 15D actions, board-blind actor) |
| [`media/`](media/) | Hardware calibration photos, MuJoCo rollout GIF previews, and full MP4 recordings |
| [`docs/TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) | Self-service Windows RTX 5060 Ti training, TensorBoard debugging, and deployment guide |
| [`docs/microduck_rolabola_plan.md`](docs/microduck_rolabola_plan.md) | Phased L0 -> L1/L2 -> Real2Sim curriculum plan |

## Training results

### Flat-ground walking baseline (`Mjlab-Velocity-Flat-MicroDuck`)

| Run | Envs | Iters | Time | Mean reward | Episode length | `air_time` / peak height |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_simple` | 2048 | 150 | 4m 38s | 0.15 -> 61.80 | 35 -> 719 (14.4 s) | 0.39 / 1.12 cm |
| `walk_600` | 2048 | 600 | 18m 52s | 0.15 -> 91.89 (peak 97.96) | 35 -> 831 (peak 876, 17.5 s) | 1.03 / 2.17 cm |

### L0 fixed-roller pitch seesaw (`Mjlab-BalanceBoard-L0-MicroDuck`)

Actor keeps the unified **65D** board-blind sensor contract (IMU angular velocity, projected gravity, 15 joint positions/velocities, last action, command block) so policies remain hot-swappable on hardware. Critic receives **78D** privileged observations including seesaw pitch angle, pitch angular velocity, and foot-on-board contact forces.

| Run | Key changes | Iters | Mean reward | Episode length | `board_flat` | `upright` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `l0_smoke` | Spawned at `env_origins` | 5 | -0.41 | 24.7 | 0.062 | 0.051 | Caught spawn offset bug (`feet_on_board = 0`); aligned spawn to `(0, 0, 0.17)`. |
| `l0_v1` | `damping=0.02`, `FEET_ON_BOARD=1.5`, `INIT_TILT=0 deg` | 300 | -0.42 -> 8.14 | 20.7 -> 62.5 (1.25 s) | 0.146 | 0.235 | High foot-contact weight and low damping froze legs in place. |
| `l0_v2` | `damping=0.08`, `FEET_ON_BOARD=0.2`, `MAX_TILT=25 deg`, `INIT_TILT=5 deg` | 600 | -1.75 -> 42.84 | 23.6 -> 596.1 (~12 s) | 0.061 | 2.238 | Reward hacking: stepped off the board onto the floor (`z=0.12 > min_z=0.10`) to farm `upright`. |
| `l0_v3` | `BOARD_FLAT=4.0`, `UPRIGHT=2.5`, `MAX_TILT=18 deg`, `min_z=0.145` | 600 | -0.67 -> 34.80 | 24.0 -> 346.0 (~7 s) | **1.312** | 1.053 | Loophole closed; genuine mid-air seesaw balancing learned (`board_flat` x21). |

## Quick start and hardware notes

<details open>
<summary><strong>Quick start (Windows native, no WSL)</strong></summary>

Copy `sim/*` into `microduck_rl/src/mjlab_microduck/robot/microduck/` and `tasks/microduck_balance_board_env_cfg.py` into `microduck_rl/src/mjlab_microduck/tasks/`, then register `Mjlab-BalanceBoard-L0-MicroDuck` in `tasks/__init__.py`.

Use the `.venv\Scripts\` binaries directly (do not run bare `uv run`, which overwrites the CUDA 12.8 PyTorch wheel on Windows with PyPI's CPU wheel):

```powershell
cd "C:\Users\User\Desktop\CPS lab\microduck_rl"
$env:WANDB_MODE = "disabled"
$env:WARP_CACHE_PATH = "C:\Users\User\Desktop\CPS lab\microduck_rl\.warp_cache"

# 5-iteration smoke test (verify contact sensors and zero NaNs)
.\.venv\Scripts\train.exe Mjlab-BalanceBoard-L0-MicroDuck --env.scene.num-envs 64 --agent.max-iterations 5 --agent.logger tensorboard --agent.run-name l0_smoke

# Full training (2048 envs, ~12-18 min on RTX 5060 Ti, auto-exports ONNX)
.\.venv\Scripts\train.exe Mjlab-BalanceBoard-L0-MicroDuck --env.scene.num-envs 2048 --agent.max-iterations 600 --agent.save-interval 150 --agent.logger tensorboard --agent.run-name l0_v3
```

Inspect the scene or replay an exported ONNX policy in MuJoCo:

```powershell
# Pure physics viewer (Load key -> STAND, Ctrl + right-drag to disturb the board)
.\.venv\Scripts\python.exe -m mujoco.viewer --mjcf src\mjlab_microduck\robot\microduck\scene_seesaw.xml

# Replay policy (--new-cmd-obs required for 65D layout; press P in terminal for random push)
.\.venv\Scripts\python.exe scripts\infer_policy.py --scene src\mjlab_microduck\robot\microduck\scene_seesaw.xml --walking models\balance_board_l0_v3.onnx --new-cmd-obs
```

See [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) for TensorBoard curves, checkpoint resumption, and troubleshooting.

</details>

<details>
<summary><strong>Hardware bring-up notes (duck-50e3 replica)</strong></summary>

- **Wi-Fi / Bluetooth coexistence:** The Radxa Zero 3W AIC8800 combo chip drops 2.4 GHz AP (`Microduck-Hotspot`) and 2.4 GHz Wi-Fi when a Classic Bluetooth gamepad streams HID reports. Move the board onto a 5 GHz router via `nmcli`, or use a 2.4 GHz USB receiver on the board.
- **GameSir Nova Lite mapping:** Paired in Classic Bluetooth Switch Pro mode (`81:B3:A8:48:5D:5B`) and persisted a custom profile to `/var/lib/padd/mappings.json` via `/run/padd/mapping.sock` swapping only `west (X)` / `north (Y)` (`307` <-> `308`) and setting `invert: false` on `ly` and `ry`.
- **Zero-position and IMU calibration:** Aligned all 15 joints to mechanical `0 deg` on the 3D-printed `zero-stand` fixture (`jackwuwei/microduck-tools`), fixing a ~20-25 deg upward head bias, then recalibrated the IMU.
- **Runtime configuration (`/etc/robot/feetech-ft5/robotd.toml`):** Runs a single unified `VelStand` policy (`stand = "none"`) at 50 Hz with `gain = 5` and `action_scale = 0.7`.

</details>

<details>
<summary><strong>Next steps (L0-b -> L1/L2 -> Real2Sim)</strong></summary>

1. Resume `l0_v3` to full 15 s episodes (`750` steps), then drop hinge damping `0.08 -> 0.02`, raise `BOARD_INIT_TILT_DEG` to `10 deg`, and enable `ENABLE_VELOCITY_PUSHES`.
2. Upgrade to L1/L2 free-rolling cylinder + free board (true rola-bola) with roller-centering reward and full domain randomization.
3. Run Phase 5 Real2Sim actuator identification for Feetech HD-1910 (friction, Kp/Kd, command delay) before deploying to the physical Microduck.

</details>

## Safety

This is experimental RL research software with no safety certification. Always release servo torque before placing the robot in a calibration fixture, test new ONNX policies in CPU MuJoCo (`infer_policy.py`) before hardware deployment, and run initial real-robot balance tests on a soft mat with a fixed fulcrum and hands ready to catch.
