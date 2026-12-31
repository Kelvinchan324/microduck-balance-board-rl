# Microduck Balance Board RL (Rola-Bola) & Hardware Bring-Up

Custom Reinforcement Learning (RL) experiments for training a **Microduck** bipedal robot (~25 cm, ~800 g, 15-DOF) to balance on a seesaw / rola-bola balance board in **MuJoCo Warp (`mjlab` + `rsl_rl` PPO)**, alongside real-hardware bring-up and calibration notes for a **Microduck Replica** (Radxa Zero 3W + Feetech HD-1910).

---

## 1. Repository Contents

```text
microduck-balance-board-rl/
├── README.md                                  # Full project log, results & findings
├── env/
│   ├── seesaw.xml                             # L0 fixed-roller pitch seesaw MJCF
│   ├── scene_seesaw.xml                       # Standalone MuJoCo 3D viewer scene
│   └── microduck_balance_board_env_cfg.py     # Asymmetric Actor-Critic RL task config
├── models/
│   ├── walk_600.onnx                          # 600-iter flat walking baseline (65D -> 15D)
│   └── balance_board_l0_v3.onnx               # L0 seesaw balancing policy (65D -> 15D)
└── docs/
    ├── TRAINING_GUIDE.md                      # Self-service Windows RTX 5060 Ti training guide
    └── microduck_rolabola_plan.md             # Phased L0 -> L1/L2 -> Real2Sim curriculum plan
```

---

## 2. Hardware Bring-Up & Calibration (`duck-50e3` Replica)

- **Board & Actuators:** Radxa Zero 3W (AIC8800 Wi-Fi/BT combo) + Feetech HD-1910 (`feetech-ft5`), 50 Hz `robotd` control loop (`gain = 5`, `action_scale = 0.7`, unified `VelStand` policy for walk + fall recovery).
- **Wi-Fi / Bluetooth Coexistence Fix:** On AIC8800, running 2.4 GHz AP (`Microduck-Hotspot`) or 2.4 GHz Wi-Fi alongside a Classic Bluetooth gamepad causes Wi-Fi dropouts. Moved the robot off hotspot via `nmcli` onto LAN (`192.168.0.109`) and documented 5 GHz Wi-Fi / 2.4 GHz USB dongle solutions.
- **GameSir Nova Lite Controller Mapping:** Re-paired in Classic Bluetooth **Switch Pro (Red)** mode (`81:B3:A8:48:5D:5B`) and wrote a permanent profile to `/var/lib/padd/mappings.json` via `padd`'s `/run/padd/mapping.sock` swapping only `west (X)` ↔ `north (Y)` (`307` ↔ `308`) and correcting `ly`/`ry` axis inversion.
- **Zero-Position & IMU Calibration:** 3D-printed the `zero-stand` calibration jig (`jackwuwei/microduck-tools`), aligned all 15 joints to mechanical `0°` (fixing a ~20–25° head pitch offset that caused backward tipping), recalibrated the IMU, and verified stable standing, recovery, and forward roll (`roulade`).

---

## 3. Local Windows RL Setup (No WSL Required)

- **Hardware:** NVIDIA GeForce RTX 5060 Ti (16 GB, Blackwell `sm_120`) on Windows 11.
- **Stack:** `pollen-robotics/microduck_rl`, Python 3.12 (`uv`), `mjlab 1.3.0`, `mujoco-warp 3.8.1`, `rsl-rl-lib 5.0.1`, `better-actuator-models` (BAM M6), `torch 2.9.1+cu128`.
- **Windows Fixes:**
  - Replaced PyPI CPU-only `torch` with `cu128` wheels (`sm_120` compatible).
  - Redirected `WARP_CACHE_PATH` to a local workspace `.warp_cache` folder.
  - Added Windows `msvcrt` keyboard support and seesaw spawn height detection (`z = 0.172 m`) to `scripts/infer_policy.py`.

---

## 4. Training Results & Experimental Log

### A. Official Flat Walking Baseline (`Mjlab-Velocity-Flat-MicroDuck`)

| Run | Envs | Iterations | Wall Time | Mean Reward | Mean Episode Length | `air_time` / Peak Foot Height |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_simple` | 2048 | 150 | 4m 38s | `0.15 → 61.80` | `35 → 719` (14.4s) | `0.39` / `1.12 cm` |
| `walk_600` | 2048 | 600 | 18m 52s | `0.15 → 91.89` (peak `97.96`) | `35 → 831` (peak `876`, ~17.5s) | `1.03` / `2.17 cm` |

### B. Custom L0 Fixed-Roller Pitch Seesaw (`Mjlab-BalanceBoard-L0-MicroDuck`)

**Architecture:**
- **Physics (`env/seesaw.xml`):** 4 cm fixed fulcrum cylinder + `22 × 16 × 1 cm` hinged pitch board (`m = 0.18 kg`, exact box inertia tensor, `friction = 1.0`, top surface `z = 0.050 m`).
- **Asymmetric Actor-Critic:** Actor keeps the unified **65D** board-blind sensor contract (IMU + joint encoders, hot-swappable on real Microduck); Critic receives **78D** privileged observations (seesaw pitch angle, angular velocity, foot-on-board contact forces).

| Run | Key Config Changes | Iters | Mean Reward | Mean Ep. Length | `board_flat` | `upright` | Key Finding |
|---|---|---:|---:|---:|---:|---:|---|
| `l0_smoke` | Initial spawn at `env_origins` | 5 | `-0.41` | `24.7` | `0.062` | `0.051` | Caught bug: `feet_on_board = 0` (robot spawned away from `(0,0)` seesaw). Fixed immediately. |
| `l0_v1` | `damping=0.02`, `FEET_ON_BOARD=1.5`, `INIT_TILT=0°` | 300 | `-0.42 → 8.14` | `20.7 → 62.5` (1.25s) | `0.146` | `0.235` | High `FEET_ON_BOARD` + low damping froze legs in place. |
| `l0_v2` | `damping=0.08`, `FEET_ON_BOARD=0.2`, `MAX_TILT=25°`, `INIT_TILT=5°` | 600 | `-1.75 → 42.84` | `23.6 → 596.1` (~12s) | `0.061` | `2.238` | **Classic Reward Hacking!** Duck jumped off the seesaw onto the floor (`z=0.12 > min_z=0.10`) to farm `upright` safely. |
| `l0_v3` | `BOARD_FLAT=4.0`, `UPRIGHT=2.5`, `MAX_TILT=18°`, `fell_off_board min_z=0.145` | 600 | `-0.67 → 34.80` | `24.0 → 346.0` (~7s) | **`1.312` (21×)** | `1.053` | Loophole closed — genuine mid-air seesaw balancing learned! |

---

## 5. Next Steps (Curriculum Roadmap)

1. **L0-b:** Resume from `l0_v3` to full 15s (`750` steps), reduce hinge `damping` from `0.08 → 0.02`, enable velocity pushes (`ENABLE_VELOCITY_PUSHES = True`), and increase `BOARD_INIT_TILT_DEG` to `10°`.
2. **L1 / L2 (True Rola-Bola):** Replace fixed hinge with a free-rolling cylinder + free board and add roller-centering reward.
3. **Phase 5 (Real2Sim):** Identify Feetech HD-1910 Kp/Kd, friction, and latency from real trajectories before deploying ONNX onto the physical Microduck.

See [`docs/TRAINING_GUIDE.md`](docs/TRAINING_GUIDE.md) and [`docs/microduck_rolabola_plan.md`](docs/microduck_rolabola_plan.md) for full commands and theory notes.
