# Heavy: Vision-Based Deep Imitation Learning for Team Fortress 2

**Heavy** is an end-to-end behavioral cloning and autonomous gameplay pipeline designed to train deep neural networks to play Valve's *Team Fortress 2* directly from raw visual observations and human gameplay demonstrations. Built in pure [PyTorch](https://pytorch.org/) and [OpenCV](https://opencv.org/), the system captures high-fps screen buffers and synchronized mouse/keyboard telemetry, trains a spatiotemporal convolutional neural network (`TF2Net`) on stacked frame sequences, and deploys the agent in real time via low-level Win32 DirectInput injection.

---

## 🚀 Key Features

- **Real-Time Telemetry & Screen Recorder (`recorder.py`)**: Synchronously grabs center-cropped game frames at 30 FPS using `mss` while tracking 16 discrete and continuous control channels using non-blocking Windows input hooks.
- **16-Dimensional Action Space**: Simultaneously records and predicts 12 movement and interaction keys (`W`, `A`, `S`, `D`, `Space`, `Shift`, `Ctrl`, `R`, `Q`, `E`, `1`, `2`, `3`), mouse clicks (LMB, RMB), and sub-pixel continuous aim displacements ($\Delta x, \Delta y$).
- **Spatiotemporal Frame Stacking**: Stacks $K=10$ consecutive RGB frames ($10 \times 3 = 30$ input channels) to provide the vision network with critical temporal velocity, player momentum, enemy trajectories, and projectile tracking.
- **Deep Convolutional Architecture (`TF2Net`)**: 4-stage convolutional backbone with strided receptive fields paired with a 4-layer multi-layer perceptron (MLP) head (~189.5M trainable parameters) processing $640 \times 360$ frames.
- **Multi-Task Hybrid Loss Function**: Jointly optimizes discrete keystroke classification via `BCEWithLogitsLoss` and continuous camera delta regression via `MSELoss`, using a targeted mouse loss weighting factor ($\lambda_{\text{mouse}} = 10.0$) to guarantee responsive aiming.
- **CUDA Mixed-Precision Training (`trainer.py`)**: Employs PyTorch Automatic Mixed Precision (`torch.amp.autocast` and `GradScaler`) to minimize VRAM footprint and accelerate training on modern NVIDIA GPUs.
- **Direct Win32 DirectInput Injection (`heavy.py`)**: Dispatches mouse commands through native Windows `user32.dll` `SendInput` structs (`MOUSEINPUT`), bypassing synthetic software blocks to ensure seamless camera look control inside the Source Engine.
- **Safe Autonomous Execution Loop**: Interactive hotkey toggles (`[` engage bot, `]` pause bot, `'` terminate) with real-time console telemetry readouts for live debugging and supervision.

---

## 🛠️ Tech Stack

- **Deep Learning**: [Python 3.9+](https://www.python.org/), [PyTorch](https://pytorch.org/) (CUDA, Torch AMP)
- **Computer Vision**: [OpenCV](https://opencv.org/) (`cv2`), [MSS](https://github.com/BoboTiG/python-mss) (Ultra-fast cross-platform screen grabber)
- **System & Automation**: [pynput](https://github.com/moses-palmer/pynput), Windows API (`ctypes.windll.user32.SendInput`)
- **Data Engineering**: [NumPy](https://numpy.org/) (Compressed `.npz` storage), [tqdm](https://github.com/tqdm/tqdm)

---

## 🏗️ Architecture Overview

```
 [ Valve Source Engine: Team Fortress 2 ]
                   │
                   ▼
  ┌─────────────────────────────────┐
  │   mss Fast Screen Capture (30 FPS) │ ──> Center Crop (2560x1440 -> 640x360 RGB)
  └─────────────────────────────────┘
                   │
                   ▼
  ┌─────────────────────────────────┐
  │  Temporal Buffer (10 Frames)     │ ──> Stacked Shape: [Batch, 30, 360, 640]
  └────────────────┬────────────────┘
                   │
                   ▼
  ┌─────────────────────────────────────────────────────────┐
  │                   TF2Net Architecture                   │
  │                                                         │
  │  [Conv2d (30 -> 32,  8x8, stride 4)] + ReLU             │
  │  [Conv2d (32 -> 64,  4x4, stride 2)] + ReLU             │
  │  [Conv2d (64 -> 64,  3x3, stride 1)] + ReLU             │
  │  [Conv2d (64 -> 128, 3x3, stride 1)] + ReLU             │
  │  [Flatten] -> Dense Feature Vector (cnnOut)             │
  │                                                         │
  │  [Linear (cnnOut -> 512)] + ReLU + Dropout(0.2)         │
  │  [Linear (512 -> 256)]    + ReLU                        │
  │  [Linear (256 -> 128)]    + ReLU                        │
  │  [Linear (128 -> 16)]     (Multi-Task Output Head)      │
  └────────────────────────┬────────────────────────────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
   [Binary Actions: 0..13]      [Continuous Aim: 14..15]
   - Keys: W, A, S, D, Jump...   - Mouse Δx (Yaw)
   - Clicks: Primary, Secondary  - Mouse Δy (Pitch)
   - Loss: BCEWithLogitsLoss     - Loss: MSELoss (x10 Weight)
             │                           │
             └─────────────┬─────────────┘
                           │
                           ▼
 [ Win32 SendInput & pynput Controller Injection ]
```

---

## 🎮 Action Space & Telemetry Specification

The system structures player actions into a 16-element vector combining discrete key states and continuous camera deltas:

| Index | Target Channel | Type | Range / Format | Description |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `w` | Binary | `0.0` or `1.0` | Move forward |
| `1` | `a` | Binary | `0.0` or `1.0` | Move left (strafe) |
| `2` | `s` | Binary | `0.0` or `1.0` | Move backward |
| `3` | `d` | Binary | `0.0` or `1.0` | Move right (strafe) |
| `4` | `space` | Binary | `0.0` or `1.0` | Jump |
| `5` | `shift` | Binary | `0.0` or `1.0` | Crouch / Walk modifier |
| `6` | `ctrl` | Binary | `0.0` or `1.0` | Duck / Crouch |
| `7` | `r` | Binary | `0.0` or `1.0` | Reload weapon |
| `8` | `q` | Binary | `0.0` or `1.0` | Last weapon switch |
| `9` | `e` | Binary | `0.0` or `1.0` | Call for Medic |
| `10` | `1` | Binary | `0.0` or `1.0` | Select Primary weapon (Minigun, Rocket Launcher, etc.) |
| `11` | `2` | Binary | `0.0` or `1.0` | Select Secondary weapon (Shotgun, Sandvich, etc.) |
| `12` | `3` | Binary | `0.0` or `1.0` | Select Melee weapon (Fists, Wrench, etc.) |
| `13` | `mouse_left` | Binary | `0.0` or `1.0` | Primary attack / fire |
| `14` | `mouse_right` | Binary | `0.0` or `1.0` | Secondary attack / spin-up / alt-fire |
| `15` | `mouseDx` | Continuous | $\mathbb{R}$ (Normalized $\div 50.0$) | Relative horizontal mouse deflection ($\Delta x$) |
| `16` | `mouseDy` | Continuous | $\mathbb{R}$ (Normalized $\div 50.0$) | Relative vertical mouse deflection ($\Delta y$) |

---

## ⚙️ Installation & Setup

### Prerequisites

- **OS**: Windows 10 or Windows 11 (required for Win32 `SendInput` and DirectInput compatibility)
- **Python**: Python 3.9 to 3.11
- **GPU**: NVIDIA GPU with CUDA support (recommended for real-time inference and training)
- **Game**: *Team Fortress 2* (free on Steam)

### Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/talonbrinkman/Heavy-AI-Agent.git
   cd Heavy-AI-Agent
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify CUDA availability:**
   ```bash
   python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   ```

---

## 📖 Usage Guide

The workflow consists of three stages: **Recording**, **Training**, and **Autonomous Execution**.

### 1. Recording Demonstrations (`recorder.py`)

Capture high-skill human gameplay to generate the training dataset:

```bash
python recorder.py
```

#### Hotkey Controls:
- **`[` (Left Bracket)**: Start recording session.
- **`]` (Right Bracket)**: Stop recording session and flush data to disk.
- **`;` (Semicolon)**: Toggle real-time OpenCV capture preview window.
- **`'` (Single Quote)**: Safely exit recorder.

#### Recording Workflow & Features:
- Automatically captures the center region of your primary display ($2560 \times 1440$ downscaled to $640 \times 360$).
- Auto-saves chunks every **6,000 frames** (~3.3 minutes per file) to prevent memory saturation and guard against data loss.
- Output files are saved into `recordings/` as compressed `.npz` archives with timestamps (e.g., `episode_20260131_190422.npz`).

---

### 2. Training the Imitation Model (`trainer.py`)

Train `TF2Net` using behavioral cloning over the collected demonstration episodes:

```bash
python trainer.py
```

#### Key Hyperparameters & Configuration:
| Parameter | Default | Description |
| :--- | :--- | :--- |
| `frameStack` | `10` | Number of sequential frames stacked as model input ($10 \times 3 = 30$ channels) |
| `frameWidth`, `frameHeight` | `640`, `360` | Spatial resolution of input frames |
| `mouseDeltaScale` | `50.0` | Normalization divisor for mouse displacement deltas |
| `mouseWeight` ($\lambda_{\text{mouse}}$) | `10.0` | Loss multiplier for continuous mouse regression vs. binary key classification |
| `lr` | `1e-4` | Learning rate for the Adam optimizer |
| `batchSize` | `1` | Trajectory batch size (sequential frame windows) |
| `epochs` | `30` | Number of complete passes over the recording dataset |
| `resumeModel` | Checkpoint name | Automatically resumes training from a prior checkpoint file |

#### Multi-Task Loss Formulation:
The network jointly minimizes cross-entropy loss for keystroke decisions and mean-squared error for aiming precision:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\hat{y}_{\text{binary}}, y_{\text{binary}}) + \lambda_{\text{mouse}} \cdot \mathcal{L}_{\text{MSE}}(\hat{y}_{\text{cont}}, y_{\text{cont}})$$

Checkpoints are automatically serialized to `models/` with embedded metrics:
`tf2_model_trainingTime{H}h_{M}m_{S}s_loss{LOSS}_epochs{EPOCH}_stack{STACK}_parameters{PARAMS}.pth`

---

### 3. Deploying the Autonomous Agent (`heavy.py`)

Run the trained policy live in *Team Fortress 2*:

```bash
python heavy.py
```

1. Launch *Team Fortress 2* (borderless windowed mode or full-screen on monitor 1).
2. Spawn into an offline bot server (e.g., `map cp_dustbowl` or `map pl_badwater` via console).
3. Run `python heavy.py` on your secondary monitor or terminal.
4. Press **`[`** to hand over control to the AI.
5. Press **`]`** at any moment to instantly revoke AI control and regain manual input.
6. Press **`'`** to exit the program.

---

## 🧠 Benchmark & Checkpoint Details

The repository includes a benchmark checkpoint trained on extensive gameplay:

| Metric | Recorded Value |
| :--- | :--- |
| **Model Filename** | `tf2_model_trainingTime13h_2m_58s_loss0.064749_epochs48_stack10_parameters189508913.pth` |
| **Total Trainable Parameters** | **189,508,913** (~189.5 Million) |
| **Cumulative Training Time** | **13 hours, 2 minutes, 58 seconds** |
| **Trained Epochs** | **48 epochs** |
| **Convergence Loss** | **0.064749** |
| **Temporal Frame Stack** | **10 frames** (0.33s historical context at 30 FPS) |

---

## 📁 Repository Structure

```
Heavy/
├── models/                   # Serialized PyTorch weights (.pth)
│   └── tf2_model_...pth      # Pretrained 189.5M parameter TF2Net checkpoint
├── recordings/               # Compressed gameplay demonstration chunks (.npz)
├── heavy.py                  # Real-time inference agent and Win32 action injector
├── recorder.py               # 30 FPS screen and mouse/keyboard telemetry recorder
├── trainer.py                # Multi-task CNN behavioral cloning training pipeline
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules for checkpoints and datasets
└── README.md                 # Project documentation
```

---

## 🔬 Engineering Challenges & Design Choices

### 1. DirectInput Camera Actuation
Standard Windows virtual key libraries fail inside Valve's Source Engine because FPS games poll raw mouse inputs through DirectInput or RawInput APIs. `heavy.py` interfaces directly with `ctypes.windll.user32.SendInput` using `MOUSEINPUT` structs, ensuring mouse displacement commands bypass synthetic desktop limitations and smoothly control first-person pitch and yaw.

### 2. Temporal Velocity via Frame Stacking
Single frames lack velocity vectors: an agent observing a single frame cannot determine whether a Soldier is jumping, falling, or firing a rocket. By stacking $K=10$ frames ($30$ channels), the 2D convolutions implicitly compute optical flow and motion derivatives across space and time.

### 3. Hybrid Multi-Task Loss Weighting
Predicting both binary states (whether `W` is held) and continuous coordinates ($\Delta x, \Delta y$) creates a multi-task optimization trade-off. Because continuous mouse errors are bounded while binary logits can diverge, a scale weight of $\lambda_{\text{mouse}} = 10.0$ and mouse delta scaling ($\div 50.0$) ensures the gradient signals for precision aim are not overwhelmed by keystroke classification.

---

## 🔮 Roadmap & Future Improvements

- [ ] **Modern Vision Backbone**: Migrate from plain convolutions to MobileNetV4 or ConvNeXt for higher representational capacity at lower inference latency.
- [ ] **Recurrent Temporal Memory**: Integrate a ConvLSTM or GRU temporal cell to replace fixed sliding-window frame stacks with unbounded memory.
- [ ] **YOLO Object Detection Pre-Pass**: Add an auxiliary loss head or pretrained crosshair detector for enemy silhouettes to improve target acquisition.
- [ ] **Reinforcement Learning (PPO)**: Transition from pure behavioral cloning to reinforcement learning fine-tuning using game state rewards via Source RCON or memory hooks.

---

## 🤝 Contributing & Disclaimer

Contributions, bug reports, and experiment suggestions are welcome!

> [!WARNING]
> This project is created for **educational and AI research purposes only**. Only run this model on local offline bot servers (`map <mapname>` in the TF2 console) or dedicated private research servers. Do **not** use automation tools on VAC-secured public servers.

