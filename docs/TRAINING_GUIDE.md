# Microduck RL 自助訓練手冊（Windows + RTX 5060 Ti）

這份手冊整理了你在這台電腦上**獨立訓練、除錯、調參、回放與部署** Microduck RL 模型的完整流程。

---

## 1. 必知環境規則（Windows 避坑）

1. **永遠使用 `.venv\Scripts\` 裡的可執行檔**（或 `uv run --no-sync`），**不要直接跑 `uv run`**，否則 `uv` 會把裝好的 CUDA 版 PyTorch（`torch 2.9.1+cu128`）覆蓋回 CPU 版。
2. 每次開新 PowerShell 訓練前，先執行這 3 行設定環境變數：
   ```powershell
   cd "C:\Users\User\Desktop\CPS lab\microduck_rl"
   $env:WANDB_MODE = "disabled"
   $env:WARP_CACHE_PATH = "C:\Users\User\Desktop\CPS lab\microduck_rl\.warp_cache"
   ```

---

## 2. 常用指令速查表

### ① 5 輪冒煙測試（每次改完程式碼或 XML **必跑**，只要 30 秒）
```powershell
.\.venv\Scripts\train.exe Mjlab-BalanceBoard-L0-MicroDuck --env.scene.num-envs 64 --agent.max-iterations 5 --agent.logger tensorboard --agent.run-name l0_smoke
```
> 檢查重點：沒有報錯、`nan_state = 0`、`feet_on_board > 0`、`board_flat > 0`。

### ② 正式訓練（2048 環境，600 輪約 12–18 分鐘，結束會自動匯出 `.onnx`）
```powershell
.\.venv\Scripts\train.exe Mjlab-BalanceBoard-L0-MicroDuck --env.scene.num-envs 2048 --agent.max-iterations 600 --agent.save-interval 150 --agent.logger tensorboard --agent.run-name l0_v3
```

### ③ 從舊模型續訓（Warm-start / 課程進階時用）
```powershell
.\.venv\Scripts\train.exe Mjlab-BalanceBoard-L0-MicroDuck --env.scene.num-envs 2048 --agent.max-iterations 600 --agent.save-interval 150 --agent.logger tensorboard --agent.run-name l0_v4 --init-checkpoint logs\rsl_rl\balance_board_l0\<舊資料夾>\model_599.pt
```

### ④ 開 TensorBoard 看即時訓練曲線
另開一個 PowerShell 視窗執行，瀏覽器打開 `http://localhost:6006`：
```powershell
cd "C:\Users\User\Desktop\CPS lab\microduck_rl"
.\.venv\Scripts\tensorboard.exe --logdir logs\rsl_rl\balance_board_l0
```

### ⑤ 純看 3D 物理場景（不載入模型，檢查模型尺寸／碰撞／阻尼）
```powershell
.\.venv\Scripts\python.exe -m mujoco.viewer --mjcf src\mjlab_microduck\robot\microduck\scene_seesaw.xml
```
* 進視窗後按 `Space` 暫停 → 左側點 `Simulation → Load key` 載入 `STAND` → 再按 `Space` 開始。
* 按住 **`Ctrl` + 滑鼠右鍵** 可以直接拖曳木板或鴨子施加外力。

### ⑥ 在 MuJoCo 3D 視窗實測訓練好的 `.onnx` 模型
```powershell
.\.venv\Scripts\python.exe scripts\infer_policy.py --scene src\mjlab_microduck\robot\microduck\scene_seesaw.xml --walking logs\rsl_rl\balance_board_l0\<資料夾名>\<檔名>.onnx --new-cmd-obs
```
* **一定要加 `--new-cmd-obs`**（65 維觀測空間）。
* 在 PowerShell 視窗按 **`P`** 會隨機推鴨子一把測試平衡；按 **`Q`** 結束。
* 如果是測平地走路模型，把 `--scene ...` 拿掉即可。

---

## 3. 你會改到的 4 個檔案位置

| 檔案 | 用途 |
|---|---|
| `src/mjlab_microduck/robot/microduck/seesaw.xml` | 平衡板物理模型：尺寸、質量、轉動慣量 $I=\frac{1}{12}m(a^2+b^2)$、摩擦係數、鉸鏈阻尼 `damping` |
| `src/mjlab_microduck/robot/microduck/scene_seesaw.xml` | 3D 檢視器與 `infer_policy.py` 載入的完整場景（合併鴨子＋平衡板＋地板） |
| `src/mjlab_microduck/tasks/microduck_balance_board_env_cfg.py` | 任務設定：最上方的 **`YOUR TUNING ZONE`**（Reward 權重、初始傾角、失敗傾角、DR 開關）與終止條件 |
| `src/mjlab_microduck/tasks/__init__.py` | 註冊新任務 ID（例如之後建 `Mjlab-BalanceBoard-L1-MicroDuck`） |

---

## 4. 看 TensorBoard 除錯的 SOP（症狀 → 原因 → 解法）

每次訓練都照這個順序看 **數據 + 3D 畫面**：

| 你看到的現象 | 最可能的原因 | 怎麼修 |
|---|---|---|
| `Mean episode length` 一直卡在 `20–60 步` | 任務太難、板子掉太快，或負懲罰太大 | 提高 `damping`、先降 `BOARD_INIT_TILT_DEG`、檢查負懲罰有沒有壓過正獎勵 |
| 存活步數很高，但**某項主要任務分（如 `board_flat`）極低** | **Reward Hacking（鑽漏洞刷分）**，例如跳下板子站在地板上刷 `upright` | 立刻開 3D 畫面抓現行！收緊 Termination（如 `min_z = 0.145`、`BOARD_MAX_TILT_DEG = 18`） |
| 畫面裡鴨子雙腿僵硬不動，撐 1–2 秒就倒 | `FEET_ON_BOARD_WEIGHT` 或 `POSE_LEGS_WEIGHT` 太高，限制了關節自由度 | 調低這兩項（`0.1–0.3`），並加一點 `BOARD_INIT_TILT_DEG = 5.0` 強迫主動修正 |
| 鴨子站得住，但關節高頻劇烈抖動 | `ACTION_RATE_WEIGHT` 太弱（上實機會震盪燒舵機） | 逐步加強 `ACTION_RATE_WEIGHT`（`-0.15 → -0.5 → -1.0`） |
| `Episode_Termination/nan_state > 0` | 物理爆炸（出生點穿透、碰撞太硬） | 檢查 `ROBOT_SPAWN_Z` 是否高於木板頂面 + `0.12 m` |
| `Mean action std` 降到 `< 0.3` 且曲線平掉 | 策略收斂完成 | 可以停訓、進 3D 畫面測推力（按 `P`），通過就進下一階段課程！ |

---

## 5. 平衡板課程進階路線（L0 → L1 → L2 → 實機）

每過一關（**條件：`Mean episode length > 650` 且 `board_flat` 明顯上升且 3D 畫面確認沒偷吃步**）再進下一關：

1. **L0-a（高阻尼固定翹翹板）**
   * `seesaw.xml`: `damping="0.08"`
   * `YOUR TUNING ZONE`: `BOARD_FLAT_WEIGHT = 4.0`, `UPRIGHT_WEIGHT = 2.5`, `FEET_ON_BOARD_WEIGHT = 0.2`, `POSE_LEGS_WEIGHT = 0.1`, `BOARD_MAX_TILT_DEG = 18.0`, `BOARD_INIT_TILT_DEG = 5.0`, `fell_off_board min_z = 0.145`
2. **L0-b（真實低阻尼 ＋ 外力干擾）**
   * 用 `--init-checkpoint` 接續 L0-a 的 `model_599.pt`
   * 把 `damping` 降回 `0.02`、`BOARD_INIT_TILT_DEG = 10.0`、`ENABLE_VELOCITY_PUSHES = True`
3. **L1 / L2（真滾筒 Rola-Bola）**
   * 把 `seesaw.xml` 的固定圓柱＋鉸鏈，改成**可自由滾動的圓柱（`<joint type="slide" axis="1 0 0"/>` + `<joint type="hinge" axis="0 1 0"/>`）**與**自由木板（`<freejoint/>`）**
   * 在 Reward 裡新增「**滾筒保持在中心附近**（`roller_center`）」與「**板子在滾筒上不滑走**」
   * 在 L1 先給滾筒較大阻尼，L2 再降到接近 0 並打開全部 Domain Randomization（摩擦、質量、質心、延遲）
4. **上實體 Microduck（`192.168.0.109`）**
   * 上傳模型：
     ```powershell
     scp logs\rsl_rl\balance_board_l0\<資料夾>\<檔名>.onnx radxa@192.168.0.109:/tmp/balance.onnx
     ```
   * 在主板放到 `/opt/robot/feetech-ft5-r5/models/balance/policy.onnx`，掛進 `/etc/robot/feetech-ft5/robotd.toml` 的 `skill`（記得沿用實機的 `"action_scale" = 0.7`、`gain = 5` 安全係數），**先在固定滾筒上＋手在旁邊護著測**！
