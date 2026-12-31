# Microduck 滾筒平衡板（Rola-Bola）RL 訓練計畫

目標：讓 Microduck 站在「平板 + 圓柱滾筒」上自己保持平衡（類似 Unitree 機器狗站在平衡板上的 demo），
**先在 MuJoCo 模擬裡練好，再考慮上實機**；同時把每一步對應到你 Google Drive「Kelvin Paper Library」裡 **Physical AI（P01–P05）** 和 **Q01** 的主題。

> [!NOTE]
> 已確認的環境：你的電腦有 **RTX 5060 Ti 16 GB**、`uv 0.11.28`，**沒有 WSL**。官方訓練框架 `pollen-robotics/microduck_rl`（mjlab + MuJoCo Warp + rsl_rl PPO）主要在 Linux 上開發，Windows 原生能不能跑要先做冒煙測試確認。

---

## 1. 整體流程

```mermaid
flowchart LR
    A["Phase 0<br/>物理概念複習"] --> B["Phase 1<br/>環境建置 + 冒煙測試"]
    B --> C["Phase 2<br/>重現官方站立/走路"]
    C --> D["Phase 3<br/>建平衡板場景 MJCF"]
    D --> E["Phase 4<br/>課程式 RL 訓練"]
    E --> F["Phase 5<br/>Real2Sim 舵機參數辨識"]
    F --> G["Phase 6<br/>匯出 ONNX + 安全實機測試"]
```

---

## 2. 各階段內容

### Phase 0 — 物理概念複習（邊做邊學）
| 物理概念 | 在平衡板任務裡的角色 | 對應你 Drive 裡的論文／筆記 |
|---|---|---|
| **質心（CoM）與支撐點** | 鴨子 CoM 必須保持在滾筒接觸線正上方，否則板子會滾走 | Q01 筆記：「好的模擬需要 friction 和 CoM」 |
| **倒立擺（Inverted pendulum）** | 鴨子＋板子＝雙層倒立擺，是整個任務的核心動力學 | Q01：real-time controller 其實是最佳化問題 |
| **滾動約束（Rolling without slipping）** | 滾筒位移 = 半徑 × 轉角；摩擦不足時會打滑 | P04（接觸力、摩擦錐） |
| **Jacobian** | 關節速度 → 腳底／CoM 速度的線性映射；理解 policy 為什麼能用腳踝修正 CoM | Q01 筆記：「忘了 Jacobian，需要複習」 |
| **PD 控制 / 舵機模型** | policy 輸出的是目標角度，Feetech 舵機用 PD 追蹤；Kp/Kd 不對就會像你現在站著前後抖 | 你實機遇到的站立震盪 |
| **Domain Randomization** | 隨機化摩擦、質量、延遲，讓 policy 不依賴模擬器的精確參數 | P05（±10% friction / ±5% inertia） |
| **系統辨識（Real2Sim）** | 從實機軌跡反推舵機摩擦／延遲，讓模擬更像真機 | P03、P05 |

### Phase 1 — 環境建置
1. Clone `pollen-robotics/microduck_rl`，用 `uv` 安裝。
2. 冒煙測試：`uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5`
3. 如果 Windows 原生失敗（mjlab / Warp 相依問題），改用 **WSL2 + Ubuntu**（需要你同意安裝，約 15 分鐘）。

### Phase 2 — 重現官方任務（確認流程正確）
- 先跑官方的 **flat velocity / standing** 任務一小段，看 TensorBoard／W&B 曲線，並用 `infer_policy.py` 在 MuJoCo viewer 看結果。
- 這一步是為了確保「訓練 → 匯出 → 回放」整條管線都通，之後出問題才知道是新任務的錯。

### Phase 3 — 建平衡板場景
依照 Microduck 的尺寸（約 25 cm 高、~800 g）等比例縮小：

| 物件 | 建議初始參數（之後隨機化） |
|---|---|
| 滾筒（cylinder） | 直徑 3–5 cm、長 20 cm、可自由滾動 |
| 平板（box） | 約 22 × 10 × 0.5 cm、可在滾筒上滑動／傾斜 |
| 摩擦係數 | 板–滾筒 0.6–1.0、腳–板 0.8–1.2（你買的防滑材料） |

### Phase 4 — 課程式訓練（Curriculum）
| 階段 | 場景難度 | 目的 |
|---|---|---|
| L0 | 滾筒固定不動（只是一塊翹翹板） | 學會用腳踝控制板子傾角 |
| L1 | 滾筒可滾但加大阻尼 | 學會 CoM 跟著接觸點移動 |
| L2 | 滾筒完全自由 + 小推力干擾 | 真正的 rola-bola 平衡 |
| L3 | 全面 Domain Randomization | 為實機遷移做準備 |

**Reward 設計草案**：
- ✅ 存活獎勵、身體直立（IMU 重力向量）、板子接近水平、CoM 在滾筒正上方
- ❌ 懲罰：關節力矩／動作變化率過大（避免抖動）、板子碰地、鴨子摔倒（終止）

### Phase 5 — Real2Sim（參考 P05）
- 在實機錄一段舵機的指令角度 vs 實際角度，擬合 Feetech HD-1910 的 Kp、摩擦、延遲，回填到模擬器。
- 這一步同時能解決你現在「站立前後抖動」的根本問題。

### Phase 6 — 實機測試
- 匯出 ONNX → 用 `scp` 放到主板 → 掛進 `robotd.toml` 的 `skill`。
- **先在固定滾筒（L0）上測**，旁邊用手護著；確認穩了才換自由滾筒。

---

## 3. 需要你決定的事
1. **訓練環境**：先試 Windows 原生，失敗再裝 WSL2？還是直接用 WSL2（比較穩）？
2. **學習方式**：
   - (a) 我寫好環境與 reward，你看結果並讀我的註解；或
   - (b) **引導式**：我搭骨架，reward 和物理參數由你親手填，我幫你檢查（學得比較紮實）。
3. 你 CPS lab 網頁上那個 Unitree demo 的連結（可選）——我想確認是「板 + 圓柱滾筒」還是「滾球／跑步機」類型，場景設計會不同。
