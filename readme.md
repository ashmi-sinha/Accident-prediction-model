# DashGuard: Dashcam Accident Risk Prediction

DashGuard estimates accident risk from dashcam video. You upload a clip, pick one of six trained models, and get back a risk-score timeline and an annotated video. It is a final-year academic project built by a team of three.

The score is a model output, not a guarantee. A high score does not mean a crash will happen, and a low score does not mean the footage is safe. This is a research prototype, not a safety system.

## Table of Contents

1. [Overview](#1-overview)
2. [How It Works](#2-how-it-works)
3. [Architecture](#3-architecture)
4. [Models](#4-models)
5. [Tech Stack](#5-tech-stack)
6. [Team](#6-team)
7. [Team Collaboration & Development Workflow](#7-team-collaboration--development-workflow)
8. [Setup](#8-setup)
9. [Dataset](#9-dataset)
10. [Preprocessing](#10-preprocessing)
11. [Training](#11-training)
12. [Evaluation](#12-evaluation)
13. [Running the App](#13-running-the-app)
14. [Security](#14-security)
15. [Project Structure](#15-project-structure)
16. [Reproducing Our Results](#16-reproducing-our-results)
17. [Troubleshooting](#17-troubleshooting)
18. [Known Issues and Open Items](#18-known-issues-and-open-items)
19. [Limitations and Future Work](#19-limitations-and-future-work)
20. [License and Acknowledgements](#20-license-and-acknowledgements)

---

## 1. Overview

Most video analysis of crashes happens after the fact. Dashcam footage from the seconds before a crash often shows warning signs, such as a car cutting in or the gap to the vehicle ahead closing quickly. DashGuard tests whether deep learning models can turn those signs into a risk score that rises before the crash.

The system:

- takes a dashcam video through a web interface,
- slides a 16-frame window across the video,
- runs the selected model on each window,
- returns the risk scores as JSON, plus an annotated MP4,
- shows the scores as a timeline next to the video.

We trained and compared six architectures on the Car Crash Dataset (CCD) so the models can be compared on the same data.

## 2. How It Works

**Spatial information** is what one frame shows: vehicles, road layout, distances. **Temporal information** is how that changes across frames: closing speed, sudden braking, lateral movement. Accident risk depends on both, so every model looks at a sequence of 16 frames, not a single image.

**Optical flow** estimates per-pixel motion between consecutive frames. We use OpenCV's Farneback method. The Two-Stream models take flow as a separate "temporal" input next to the RGB "spatial" input, so motion is given to the network directly.

Training and inference handle data differently:

| | Training (offline) | Inference (backend) |
|---|---|---|
| Frames | Extracted to JPEG files | Extracted from the uploaded video |
| Optical flow | Precomputed and stored as PNGs | Computed on the fly |
| Input | 16-frame clips (NPZ files, or loaded on the fly for Two-Stream models) | 16-frame sliding window, stride 1 |
| Labels | Accident frame per crash video | None; the model outputs risk scores |

## 3. Architecture


| Component | What it does |
|---|---|
| FastAPI backend (`main.py`) | Receives the video, loads the chosen model, runs frame extraction, optical flow and sliding-window inference, and returns JSON and the annotated video. All six models are loaded at startup; any with a missing checkpoint is skipped with a warning. |
| PyTorch models (`models/`) | Turn a 16-frame input into a risk output. |
| OpenCV | Frame extraction and Farneback flow, both offline (dataset) and online (backend). |
| imageio + ffmpeg | Re-encodes the annotated video to H.264 so browsers can play it. |
| React frontend (`accident-frontend/`) | Drag-and-drop upload, model selector, progress bar, video playback, risk chart. |
| Chart.js | Draws the risk-score timeline. |

## 4. Models

| Model ID | Architecture | Description | Train script | Checkpoint |
|---|---|---|---|---|
| `3dcnn` | Accident 3D CNN | Fast, lightweight 3D convolutional baseline | `train.py` | `accident_model.pth` |
| `cnn_lstm` | CNN + LSTM | ResNet18 frame encoder with LSTM over time | `train_cnn_lstm.py` | `cnn_lstm_best.pth` |
| `two_stream` | Two-Stream CNN | Separate RGB and optical-flow 3D CNN streams | `train_two_stream.py` | `two_stream_best.pth` |
| `cnn_transformer` | CNN + Transformer | ResNet18 encoder with Transformer attention over time | `train_cnn_transformer.py` | `cnn_transformer_best.pth` |
| `two_stream_resnet` | Two-Stream ResNet | Two-stream network with pretrained ResNet18 backbones | `train_two_stream_resnet.py` | `two_stream_resnet_best.pth`, `two_stream_resnet_final.pth` |
| `two_stream_transformer` | Two-Stream Transformer | ResNet18 + Transformer per stream, fused for prediction | `train_two_stream_transformer.py` | `two_stream_transformer_best.pth`, `two_stream_transformer_final.pth` |

In short, the models differ in how they handle time. The 3D CNN convolves over space and time together. CNN+LSTM and CNN+Transformer encode each frame with ResNet18 and then model the sequence with recurrence or attention. The Two-Stream models process appearance and motion separately and fuse them.

`two_stream_transformer` is the model we recommend and the best performer in our experiments. Run the evaluation ([Section 12](#12-evaluation)) to get the exact numbers on your split. Architecture details (layers, fusion, input size) are in `models/`.

## 5. Tech Stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch, torchvision |
| Vision and data | OpenCV (`opencv-python-headless`), NumPy, pandas, scikit-learn, matplotlib, seaborn, tqdm |
| Video output | imageio[ffmpeg], ffmpeg |
| Backend | Python 3.10/3.11, FastAPI, Uvicorn, python-multipart |
| Frontend | React 19, Vite 8, Chart.js, Node.js 20/22, npm 10+ |
| Optional | `ultralytics` (YOLOv8), only for `inference/inference.py` |

## 6. Team

| Member | Main area |
|---|---|
| Member 1: `Nagasaketh` | Data engineering and computer vision preprocessing |
| Member 2: `Lohith Kumar PS` | Deep learning and model development |
| Member 3: `Ashmi Sinha` | Backend, inference integration and application security |

These are main areas of ownership, not separate silos. All three of us worked at the same time across the project and helped each other on integration, debugging and testing (see [Section 7](#7-team-collaboration--development-workflow)).

**Member 1: data and preprocessing**
- CCD download and organisation
- Frame extraction with OpenCV
- Automated accident-frame estimation and manual verification
- CLAHE enhancement
- Farneback optical-flow generation
- Spatiotemporal clip generation
- Labels and the train/validation/test split

**Member 2: models**
- The six architectures listed in [Section 4](#4-models)
- Training and hyperparameter tuning
- Checkpoint management
- Evaluation with AUC, accuracy, precision, recall and F1

**Member 3: backend and security**
- FastAPI backend and REST API design
- Integrating all six models behind one model-selection interface
- Video upload and processing pipeline
- Frame extraction, 16-frame sliding-window inference and on-the-fly optical flow at inference time
- Risk-score generation, annotated MP4 output and JSON responses
- Backend testing and debugging
- Upload security: file validation, upload limits, filename sanitisation, input validation, error handling and file management (see [Section 14](#14-security))

The React frontend and the documentation were shared work.

## 7. Team Collaboration & Development Workflow

We did not hand work from one person to the next. The three areas depend on each other, so we worked in parallel and agreed on interfaces early:

- **Data and models (Members 1 and 2):** input dimensions, the 16-frame sequence length, label format and the train/val/test CSVs.
- **Models and backend (Members 2 and 3):** model constructor arguments, input and output format, and checkpoint names. A checkpoint can only be loaded into an architecture built with the same hyperparameters.
- **Data and backend (Members 1 and 3):** keeping inference preprocessing consistent with training (frame size, normalisation, Farneback settings, window length and stride).
- **Everyone:** end-to-end validation, where backend output is checked against the offline evaluation for the same videos.

## 8. Setup

### Requirements

| Requirement | Version |
|---|---|
| GPU | NVIDIA, 4 GB VRAM or more (tested on RTX 3050 4 GB and RTX 4060 Laptop 8 GB) |
| RAM | 16 GB recommended |
| Disk | about 50 GB free for dataset, frames, flow and clips |
| Python | 3.10 or 3.11 |
| CUDA Toolkit | 11.8 or 12.1 (must match your PyTorch build) |
| Node.js | 20.x or 22.x (needed by Vite 8 / React 19) |
| npm | 10.x or later |
| Git | any recent version |
| ffmpeg | required for video re-encoding (`imageio[ffmpeg]`) |

On Windows, install ffmpeg and add it to `PATH` (https://ffmpeg.org/download.html or `winget install ffmpeg`).

### Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd <repo-root>

# Create environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux / macOS)
source venv/bin/activate
```

### Install PyTorch (GPU)

Pick your CUDA version at https://pytorch.org/get-started/locally/. For CUDA 12.1:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CUDA 11.8:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Check it worked:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

Expected output: `True  12.1` (or your CUDA version).

### Install Python dependencies

```bash
pip install fastapi uvicorn python-multipart
pip install opencv-python-headless numpy pandas tqdm
pip install scikit-learn matplotlib seaborn
pip install imageio[ffmpeg]
pip install torchvision
```

Or in one command:

```bash
pip install fastapi uvicorn python-multipart opencv-python-headless \
    numpy pandas tqdm scikit-learn matplotlib seaborn imageio[ffmpeg]
```

On zsh, quote the extra: `"imageio[ffmpeg]"`.

### Install frontend dependencies

```bash
cd accident-frontend
npm install
cd ..
```

Check with `node --version` and `npm --version` (Node 20+, npm 10+).

## 9. Dataset

We use the Car Crash Dataset (CCD), which contains dashcam footage of crash and normal driving.

Download the `Crash` and `Normal` video folders from the [CCD Google Drive folder](https://drive.google.com/drive/folders/1NUwC-bkka0-iPqhEhIgsXWtj0DA2MR-F?usp=sharing), then arrange them like this:

```
<repo-root>/
└── data/
    └── videos/
        ├── crash/
        │   ├── 000001.mp4
        │   ├── 000002.mp4
        │   └── ...
        └── normal/
            ├── 000001.mp4
            ├── 000002.mp4
            └── ...
```

Create the folders if needed:

```bash
mkdir -p data/videos/crash
mkdir -p data/videos/normal
mkdir -p data/excels
```

Put the crash videos in `data/videos/crash/` and the normal videos in `data/videos/normal/`. The dataset has its own terms of use.

## 10. Preprocessing

Run these from the project root, in order. Each step uses the output of the one before.

### Step 1: Extract frames

Extracts JPEG frames from every video at its native FPS.

```bash
python preprocessing/frame_extraction.py
```

Output: `data/frames/crash/<video_id>/frame_00000.jpg ...` and `data/frames/normal/<video_id>/frame_00000.jpg ...`

### Step 2: Estimate accident frames (automated)

Estimates the accident frame in each crash video using motion-score analysis.

```bash
python preprocessing/accident_frame_prediction.py
```

Output: `data/excels/predicted_accident_frames.csv`

### Step 3: Verify accident frames (manual)

Opens each crash video so you can confirm or correct the predicted frame.

```bash
python preprocessing/accident_frames_finalisation.py
```

Controls: `d` next frame, `a` previous frame, `q` close the frame window. At the prompt: `y` = correct, `n` = enter the correct frame number, `q` = quit.

Output: `data/excels/final_accident_frames.csv`

This step is slow, so we split it between team members. To skip it and use the automated labels only, copy `predicted_accident_frames.csv` to `final_accident_frames.csv` and add a `Validity` column set to `"Verified"` on every row. The labels are then unverified estimates, so results may differ from ours.

### Step 4: Optical flow PNGs

Computes dense Farneback flow between consecutive frames and saves compressed PNGs, using all available CPU cores. Takes 25 to 60 minutes depending on your CPU.

```bash
python preprocessing/generate_optical_flow_png.py
```

Output: `data/optical_flow_png/crash/<video_id>/<stem>.png` and `data/optical_flow_png/normal/<video_id>/<stem>.png`

### Step 5: Spatiotemporal NPZ clips

Builds 16-frame sliding-window clips as compressed `.npz` files for the 3D CNN, CNN+LSTM and CNN+Transformer models.

```bash
python preprocessing/generate_spatiotemporal_clips_enhanced_npz.py
```

Output: `data/processed/clips_enhanced_npz/crash/*.npz`, `data/processed/clips_enhanced_npz/normal/*.npz`, `data/processed/labels_enhanced_npz.csv`

### Step 6: Two-stream labels CSV

Creates the index CSV for the Two-Stream models. No NPZ files are written; frames are loaded on the fly during training.

```bash
python preprocessing/generate_two_stream_labels.py
```

Output: `data/processed/labels_two_stream.csv`

### Step 7: Train/validation/test split

Does a video-level stratified split: 70% train, 15% validation, 15% test.

```bash
python preprocessing/split_dataset.py
```

Output in `data/processed/`:
- `labels_enhanced_npz_train.csv`, `labels_enhanced_npz_val.csv`, `labels_enhanced_npz_test.csv`
- `labels_two_stream_train.csv`, `labels_two_stream_val.csv`, `labels_two_stream_test.csv`

The split uses `RANDOM_SEED = 42` in `preprocessing/split_dataset.py`. Keep it if you want the same splits we used.

CLAHE enhancement of the extracted frames appears in the [reproduction checklist](#16-reproducing-our-results) but has no step or script here. See [Known Issues](#18-known-issues-and-open-items), item 1.

## 11. Training

Run from the project root. Each script keeps the best validation-loss checkpoint in `checkpoints/`.

```bash
mkdir -p checkpoints
```

```bash
python train.py                          # 3D CNN (fastest)  -> checkpoints/accident_model.pth
python train_cnn_lstm.py                 # CNN + LSTM        -> checkpoints/cnn_lstm_best.pth
python train_cnn_transformer.py          # CNN + Transformer -> checkpoints/cnn_transformer_best.pth
python train_two_stream.py               # Two-Stream CNN    -> checkpoints/two_stream_best.pth
python train_two_stream_resnet.py        # Two-Stream ResNet -> checkpoints/two_stream_resnet_best.pth
                                         #                      checkpoints/two_stream_resnet_final.pth
python train_two_stream_transformer.py   # Two-Stream Transformer (recommended)
                                         #   -> checkpoints/two_stream_transformer_best.pth
                                         #   -> checkpoints/two_stream_transformer_final.pth
```

Two-Stream ResNet saves both a best-validation-loss checkpoint (`_best`) and the final-epoch one (`_final`). Two-Stream Transformer works the same way.

Optional flags for the Two-Stream Transformer:

```bash
python train_two_stream_transformer.py \
    --epochs 15 \
    --batch-size 16 \
    --d-model 256 \
    --nhead 8 \
    --num-layers 4 \
    --compile         # torch.compile for ~20% speedup (adds ~3 min first epoch)
```

Rough training times on an RTX 3050 4 GB:

| Model | Batch size | Epochs | Time |
|---|---|---|---|
| 3D CNN | 4 | 10 | ~2 hours |
| CNN + LSTM | 16 | 10 | ~3 hours |
| CNN + Transformer | 32 | 10 | ~4 hours |
| Two-Stream CNN | 6 | 10 | ~3 hours |
| Two-Stream ResNet | 4 | 10 | ~5 hours |
| Two-Stream Transformer | 16 | 15 | ~8 hours |

## 12. Evaluation

### Split and leakage

Clips come from a sliding window, so neighbouring clips from the same video are nearly identical. A random clip-level split would put near-duplicates in both train and test, and the scores would look better than they really are. We split by video instead: every clip of a video goes to the same partition, and stratification keeps the crash/normal ratio similar across partitions.

### Method

We pick checkpoints using the validation set and compare models on the held-out test set, which is never used for training or checkpoint selection. This matters because only unseen videos tell you whether a model generalises. We report AUC, accuracy, precision, recall and F1.

Evaluate all six models:

```bash
python evaluation/evaluate_all_models.py
```

This loads each model from its checkpoint, runs it on the test CSVs, prints a comparison table, and saves `metrics_summary_test.csv`, `roc_comparison_test.png` and `cm_comparison_test.png`.

Evaluate a single model:

```bash
# 3D CNN only
python evaluation/New\ folder/evaluate_3d_cnn.py

# CNN + LSTM only
python evaluation/New\ folder/evaluate_cnn_lstm.py

# Two-Stream CNN only
python evaluation/New\ folder/evaluate_two_stream.py

# Two-Stream ResNet only
python evaluation/New\ folder/evaluate_two_stream_resnet.py
```

CNN+Transformer and Two-Stream Transformer are evaluated through `evaluate_all_models.py`.

Your numbers will be in `metrics_summary_test.csv` after the run.

## 13. Running the App

Run the backend and the frontend at the same time.

**Backend**, from the project root with the virtual environment active:

```bash
uvicorn main:app --reload --port 8000
```

On startup it loads all six models from `checkpoints/` (skipping any with a missing checkpoint and printing a warning), serves the API at `http://localhost:8000`, and saves annotated videos to `outputs/`.

Check it is healthy:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "device": "cuda",
  "models_loaded": {
    "3dcnn": true,
    "cnn_lstm": true,
    ...
  }
}
```

A `false` under `models_loaded` usually means that checkpoint is missing or misnamed ([Section 16](#16-reproducing-our-results)).

**Frontend**, in a second terminal:

```bash
cd accident-frontend
npm run dev
```

Open **http://localhost:5173**, then:

1. Drag and drop a dashcam video (MP4, AVI or MOV) onto the upload zone.
2. Choose one of the six models.
3. Click **Analyze Video**.
4. Wait for inference to finish (a progress bar is shown).
5. View the annotated video, the risk-score timeline and the model interpretation.

To test end to end, run each model on a few short clips (including held-out test videos), compare the backend scores with the offline evaluation for the same videos, and try failure cases such as a missing checkpoint or a non-video file.

## 14. Security

The backend accepts file uploads and decodes them, so the upload path matters.

**In place**
- CORS allows only `http://localhost:5173`.
- Models with missing checkpoints are skipped at startup with a warning instead of crashing the server.
- `main.py` does not depend on the optional `ultralytics` package.

**Upload hardening checklist** (part of the backend workstream; tick what `main.py` implements)
- [ ] File type validation (extension, content type and file signature)
- [ ] Upload size limit
- [ ] Filename sanitisation or server-generated filenames
- [ ] Input validation, including model ID checked against the six valid IDs
- [ ] Error handling that does not expose stack traces or server paths
- [ ] Safe file management (temporary files cleaned up, controlled output directory)

**Recommended before any non-local deployment**
- Limit video length, resolution and frame count. Stride-1 windows with per-frame optical flow make cost grow with video length.
- Add authentication and rate limiting; there is none by default.
- Serve outputs from a controlled route with randomised filenames.
- Keep OpenCV, ffmpeg and Python dependencies updated, and run `pip-audit` and `npm audit`.
- Restrict CORS to the real frontend origin, serve over HTTPS, and drop `--reload`.

Dashcam footage can contain faces and licence plates, so think about privacy before storing or sharing uploads.

## 15. Project Structure

```
<repo-root>/
├── accident-frontend/          # React + Vite frontend
│   ├── src/
│   │   ├── components/         # DropZone, Header, Footer, RiskChart, ModelSelector
│   │   ├── hooks/              # useAnalyze: upload + inference hook
│   │   ├── pages/              # HomePage, ResultPage
│   │   ├── styles/             # CSS modules
│   │   └── utils/              # helpers.js: formatting, model lists
│   └── package.json
│
├── checkpoints/                # Saved model weights (created after training)
│
├── data/                       # Dataset (created during preprocessing)
│   ├── videos/crash/           # Raw crash videos
│   ├── videos/normal/          # Raw normal videos
│   ├── frames/                 # Extracted JPEG frames
│   ├── optical_flow_png/       # Farneback flow as PNG
│   ├── excels/                 # Annotation CSVs
│   └── processed/              # NPZ clips and label CSVs
│
├── dataset/                    # PyTorch Dataset and DataLoader classes
│   ├── video_clip_dataset.py
│   ├── dataloader.py
│   ├── two_stream_dataset.py
│   ├── two_stream_resnet_dataset.py
│   └── ...
│
├── evaluation/                 # Evaluation scripts and metrics
│   ├── evaluate_all_models.py
│   └── New folder/             # Per-model evaluation scripts
│
├── inference/                  # Standalone inference scripts
│   ├── inference.py            # Unified multi-model inference with HUD
│   ├── infer_cnn_lstm.py
│   ├── infer_two_stream_resnet.py
│   └── ...
│
├── models/                     # Model architecture definitions
│   ├── accident_3d_cnn.py
│   ├── cnn_lstm.py
│   ├── cnn_transformer.py
│   ├── two_stream_cnn.py
│   ├── two_stream_resnet.py
│   └── two_stream_transformer.py
│
├── outputs/                    # Annotated output videos (created by backend)
│
├── preprocessing/              # Data preparation scripts
│   ├── frame_extraction.py
│   ├── accident_frame_prediction.py
│   ├── accident_frames_finalisation.py
│   ├── generate_optical_flow_png.py
│   ├── generate_spatiotemporal_clips_enhanced_npz.py
│   ├── generate_two_stream_labels.py
│   └── split_dataset.py
│
├── main.py                     # FastAPI backend
├── train.py                    # 3D CNN training
├── train_cnn_lstm.py
├── train_cnn_transformer.py
├── train_two_stream.py
├── train_two_stream_resnet.py
└── train_two_stream_transformer.py
```

## 16. Reproducing Our Results

Follow these steps in order.

```
[ ] 1. Download CCD dataset and place videos in data/videos/crash/ and data/videos/normal/
[ ] 2. Run: python preprocessing/frame_extraction.py
[ ] 3. Run: python preprocessing/accident_frame_prediction.py
[ ] 4. Run: python preprocessing/accident_frames_finalisation.py  (manual verification)
[ ] 5. Apply CLAHE enhancement to data/frames/ -> data/frames_enhanced/
[ ] 6. Run: python preprocessing/generate_optical_flow_png.py
[ ] 7. Run: python preprocessing/generate_spatiotemporal_clips_enhanced_npz.py
[ ] 8. Run: python preprocessing/generate_two_stream_labels.py
[ ] 9. Run: python preprocessing/split_dataset.py
[ ] 10. Train all six models (see Section 11)
[ ] 11. Run: python evaluation/evaluate_all_models.py
```

The evaluation script looks for these exact checkpoint filenames in `checkpoints/`:

| Model | Checkpoint file |
|---|---|
| 3D CNN | `accident_model.pth` |
| CNN + LSTM | `cnn_lstm_best.pth` |
| CNN + Transformer | `cnn_transformer_best.pth` |
| Two-Stream CNN | `two_stream_best.pth` |
| Two-Stream ResNet | `two_stream_resnet_final.pth` |
| Two-Stream Transformer | `two_stream_transformer_best.pth` |

Keep `RANDOM_SEED = 42` in `preprocessing/split_dataset.py` to get the same train/val/test splits.

## 17. Troubleshooting

**CUDA out of memory.** Reduce the batch size in the training script. For Two-Stream ResNet on a 4 GB GPU, use `BATCH_SIZE = 4` with `GRAD_ACCUM = 4` (already the default). For Two-Stream Transformer on 8 GB, use `--batch-size 8` if 16 runs out of memory.

**Video writer fails on Windows.** Make sure `ffmpeg` is installed and on your `PATH`. The backend uses `imageio[ffmpeg]` to re-encode output videos to H.264 for browser playback. Run `ffmpeg -version` to check.

**Frontend cannot connect to the backend.** The backend must run on port 8000 (`uvicorn main:app --port 8000`) and the frontend on port 5173. The frontend is hardcoded to `http://localhost:8000`, and CORS allows `http://localhost:5173`.

**`No module named 'models'` during training.** Run training scripts from the project root:

```bash
# Correct
cd <repo-root>
python train.py

# Wrong
cd checkpoints
python ../train.py
```

**Optical flow generation is slow.** The script uses `cpu_count() - 2` workers (4 on a 6-core CPU). Raise `NUM_WORKERS` in `preprocessing/generate_optical_flow_png.py` if you have more cores and enough RAM, since each worker holds frame data in memory.

**`ModuleNotFoundError: No module named 'ultralytics'`.** Only `inference/inference.py` needs it (YOLOv8 overlays). Install it with `pip install ultralytics`. The FastAPI backend (`main.py`) does not need it.

## 18. Known Issues and Open Items

These came up while consolidating the project documentation. We have not resolved them by guessing; each needs checking against the code.

| # | Issue | Detail |
|---|---|---|
| 1 | CLAHE step is not scripted in the preprocessing steps | The reproduction checklist (step 5) applies CLAHE to `data/frames/` and writes `data/frames_enhanced/`, but [Section 10](#10-preprocessing) has no CLAHE script and `data/frames_enhanced/` is not in the project structure. It is also unclear which later scripts read `frames` versus `frames_enhanced`. |
| 2 | Checklist and preprocessing steps differ | Section 10 has 7 steps. The checklist has 11 items because it adds the download, CLAHE, training and evaluation. |
| 3 | Two-Stream ResNet checkpoint | Training keeps a best-validation-loss file and the other models are evaluated from `_best` checkpoints, but evaluation expects `two_stream_resnet_final.pth` for this model. It is not stated which file `main.py` loads. |
| 4 | Training versus inference optical flow | Training reads precomputed flow stored as PNGs. The backend computes flow on the fly. Any difference in encoding or scaling would make the two inconsistent. |
| 5 | CLAHE at inference | If training frames are CLAHE-enhanced, it is not stated whether the backend applies the same step. |
| 6 | Flow in NPZ clips | It is not stated whether `3dcnn`, `cnn_lstm` and `cnn_transformer` use flow channels. |
| 7 | Headless OpenCV | Step 3 of preprocessing opens an interactive window, but `opencv-python-headless` has no GUI support. If the script uses `cv2.imshow`, install `opencv-python` for that step. |
| 8 | Labels and thresholds | The labelling rule relative to the accident frame, the output type (probability or logit) and the threshold behind accuracy, precision, recall and F1 are not documented. |
| 9 | Splits across CSV families | The NPZ and two-stream CSVs are split by one script, but it is not stated that both use identical video-to-split assignments. |
| 10 | Batch size versus GPU | The training table is for an RTX 3050 4 GB and lists batch size 16 for Two-Stream Transformer, while Troubleshooting suggests `--batch-size 8` if 16 runs out of memory on 8 GB. |
| 11 | Evaluation scripts | Only four models have individual evaluation scripts documented. |
| 12 | API reference | Only `/health` is documented. The upload endpoint path, request fields, response schema and how the annotated MP4 is served are not. |
| 13 | Results | No metrics are included in the source documentation, so none are reported here. Record yours from `metrics_summary_test.csv`. |
| 14 | "Real-time" | The original project description says real-time, but there are no latency or throughput measurements, so this README does not claim it. |
| 15 | Dependencies | There is no `requirements.txt`, `torchvision` is listed twice, and the Chart.js package is not listed in the setup steps. |
| 16 | Security measures | None of the upload-hardening items in [Section 14](#14-security) is confirmed in the source documentation. |

## 19. Limitations and Future Work

**Limitations**
- It is a research prototype and should not be used for driving decisions.
- Models are trained and tested only on CCD. Other cameras, regions, weather and traffic may give worse results.
- Accident-frame labels come from an automated estimate plus manual review, so labelling errors affect training and evaluation.
- We have not benchmarked latency or throughput, so we make no real-time claim.
- Evaluation uses one fixed split (seed 42) without confidence intervals, so small differences between models may not be meaningful.
- Training takes hours per model on a single consumer GPU.

**Future work**
- Benchmark inference speed per model.
- Evaluate on more datasets and across several seeds, and measure how early the risk rises before the crash.
- Calibrate risk scores and document a threshold.
- Add automated backend tests (for example `pytest` with FastAPI's `TestClient`) and CI.
- Add job queueing, authentication and rate limiting to the backend.
- Add a `requirements.txt`, a Dockerfile and config through environment variables.
- Rename `evaluation/New folder/` to a name without spaces.

## 20. License and Acknowledgements

This project is for academic research purposes. The CCD dataset is subject to its own terms of use; refer to the dataset source for licensing information.

- Car Crash Dataset (CCD), provided via Google Drive
- PyTorch and torchvision for model training
- OpenCV for frame processing and optical flow
- Chart.js for risk-score visualisation
- FastAPI for the inference backend
- Vite and React for the frontend
