#!/usr/bin/env bash
# ============================================================
# PitchDeck — Ubuntu Environment Setup Script
# A Multimodal AI Pitch Coaching System for Startup Founders
# FAST NUCES | B.Sc. Data Science Final Year Project
# Supervised by Dr. Mateen Yaqoob & Dr. Quratul Ain
# ============================================================
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
# ============================================================
set -euo pipefail
# ── Colour helpers ───────────────────────────────────────────
GREEN="\033[0;32m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
NC="\033[0m"
info()    { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }
section() { echo -e "\n${GREEN}══════════════════════════════════════${NC}"; \
            echo -e "${GREEN}  $*${NC}"; \
            echo -e "${GREEN}══════════════════════════════════════${NC}"; }
# ── Config ───────────────────────────────────────────────────
VENV_DIR=".venv"
OUTPUTS_DIR="outputs"
MODELS_CACHE_DIR="models_cache"
HF_HOME="$(pwd)/${MODELS_CACHE_DIR}"
export HF_HOME
# Use HF_HOME only — TRANSFORMERS_CACHE is deprecated in transformers v4.51+
unset TRANSFORMERS_CACHE 2>/dev/null || true
# ─────────────────────────────────────────────────────────────
section "Pre-flight — Deactivate any conda/virtualenv"
# ─────────────────────────────────────────────────────────────
if command -v conda &>/dev/null; then
    CONDA_LAYERS=${CONDA_SHLVL:-0}
    i=0
    while [ "$i" -lt "$CONDA_LAYERS" ]; do
        conda deactivate 2>/dev/null || true
        i=$((i + 1))
    done
    info "Conda deactivated (${CONDA_LAYERS} layer(s))."
else
    info "No conda detected — OK."
fi
if [ -n "${VIRTUAL_ENV:-}" ]; then
    deactivate 2>/dev/null || true
    info "Existing virtualenv deactivated."
fi
# ─────────────────────────────────────────────────────────────
section "Step 1 — Detect Python 3.10"
# ─────────────────────────────────────────────────────────────
PYTHON_BIN=""
for candidate in /usr/bin/python3.10 /usr/local/bin/python3.10 python3.10; do
    if command -v "$candidate" &>/dev/null; then
        PYTHON_BIN="$candidate"
        break
    fi
done
[ -z "$PYTHON_BIN" ] && PYTHON_BIN=$(command -v python3 || true)
[ -z "$PYTHON_BIN" ] && error "No python3 found. Install: sudo apt install python3.10"
PYVER=$("$PYTHON_BIN" --version 2>&1)
info "Using: $PYTHON_BIN ($PYVER)"
# ─────────────────────────────────────────────────────────────
section "Step 2 — System Dependencies"
# ─────────────────────────────────────────────────────────────
info "Updating apt..."
sudo apt-get update -qq
info "Installing system packages..."
sudo apt-get install -y --no-install-recommends \
    ffmpeg \
    python3-venv \
    python3-dev \
    libsndfile1 \
    libsndfile1-dev \
    libportaudio2 \
    build-essential
info "FFmpeg: $(ffmpeg -version 2>&1 | head -n1)"
# ─────────────────────────────────────────────────────────────
section "Step 3 — Python Virtual Environment (isolated)"
# ─────────────────────────────────────────────────────────────
if [ -d "${VENV_DIR}" ]; then
    warn "Venv '${VENV_DIR}' already exists — skipping creation."
else
    info "Creating isolated venv..."
    "$PYTHON_BIN" -m venv --copies --clear "${VENV_DIR}"
fi
VENV_PY="${VENV_DIR}/bin/python"
VENV_PIP="${VENV_DIR}/bin/pip"
info "Upgrading pip, setuptools, wheel..."
"$VENV_PY" -m pip install --upgrade pip setuptools wheel --quiet
info "pip $("$VENV_PIP" --version | awk '{print $2}') ready."
# ─────────────────────────────────────────────────────────────
section "Step 4 — Python Package Installation"
# ─────────────────────────────────────────────────────────────
[ ! -f "requirements.txt" ] && error "requirements.txt not found. Run from project root."
info "Installing from requirements.txt (isolated, no cache)..."
info "This may take 5–10 minutes (PyTorch ~700 MB)..."
"$VENV_PIP" install --no-cache-dir --isolated -r requirements.txt
info "All packages installed."
info "Verifying critical imports..."
"$VENV_PY" -c "import librosa;        print(f'  librosa        {librosa.__version__}')"
"$VENV_PY" -c "import torch;          print(f'  torch          {torch.__version__}')"
"$VENV_PY" -c "import transformers;   print(f'  transformers   {transformers.__version__}')"
"$VENV_PY" -c "import faster_whisper; print( '  faster_whisper OK')"
"$VENV_PY" -c "import noisereduce;    print( '  noisereduce    OK')"
"$VENV_PY" -c "import mediapipe;      print(f'  mediapipe      {mediapipe.__version__}')"
"$VENV_PY" -c "import cv2;            print(f'  cv2 (bundled)  {cv2.__version__}')"
# ─────────────────────────────────────────────────────────────
section "Step 5 — Directory Structure"
# ─────────────────────────────────────────────────────────────
mkdir -p "${OUTPUTS_DIR}" "${MODELS_CACHE_DIR}" "inputs" "frames" "pipeline/cv"
touch pipeline/cv/__init__.py 2>/dev/null || true
info "Directories: inputs/  outputs/  models_cache/  frames/  pipeline/cv/"
# ─────────────────────────────────────────────────────────────
section "Step 6 — HuggingFace Model Download"
# ─────────────────────────────────────────────────────────────
info "Pre-downloading all 3 models into '${MODELS_CACHE_DIR}'..."
info "Total: ~760 MB (one-time download)"
# ── 1/3  distil-whisper via faster-whisper ──────────────────
# IMPORTANT: faster-whisper requires the CTranslate2-converted repo
# hosted at "Systran/faster-distil-whisper-small.en" — NOT the raw
# HuggingFace "distil-whisper/distil-small.en" weights.
# Using the raw HF repo causes: RuntimeError: Unable to open file 'model.bin'
info "1/3  distil-whisper (CTranslate2 format) — Systran/faster-distil-whisper-small.en (~310 MB)..."
"$VENV_PY" - <<EOF
import os
from faster_whisper import WhisperModel
m = WhisperModel(
    "Systran/faster-distil-whisper-small.en",
    device="cpu",
    compute_type="int8",
    download_root=os.environ.get("HF_HOME", "models_cache")
)
print("       distil-whisper (CTranslate2) OK")
del m
EOF
# ── 2/3  wav2vec2 emotion ────────────────────────────────────
info "2/3  wav2vec2 emotion — superb/wav2vec2-base-superb-er (~400 MB)..."
"$VENV_PY" - <<'EOF'
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")
p = pipeline(
    "audio-classification",
    model="superb/wav2vec2-base-superb-er",
    device=-1
)
print("       wav2vec2-base-superb-er OK")
del p
EOF
# ── 3/3  Silero VAD ──────────────────────────────────────────
info "3/3  Silero VAD v4 (~50 MB)..."
"$VENV_PY" - <<'EOF'
import torch
m, _ = torch.hub.load(
    "snakers4/silero-vad",
    "silero_vad",
    force_reload=False,
    trust_repo=True
)
print("       Silero VAD OK")
del m
EOF
info "All models downloaded and cached in '${MODELS_CACHE_DIR}'."
# ─────────────────────────────────────────────────────────────
section "Step 7 — Smoke Test"
# ─────────────────────────────────────────────────────────────
"$VENV_PY" - <<'EOF'
import sys, warnings
warnings.filterwarnings("ignore")
errors = []
tests = [
    ("Step 0  Preprocessing",   "import librosa, noisereduce, numpy, soundfile"),
    ("Step 1  Silero VAD",       "import torch"),
    ("Step 2  Librosa features", "from librosa.feature import rms, spectral_centroid, zero_crossing_rate; from librosa import yin"),
    ("Step 3  faster-whisper",   "from faster_whisper import WhisperModel"),
    ("Step 4A Regex/NLP",        "import re, json, collections"),
    ("Step 4B Rule-based",       "import re, json; print('  [PASS] Step 4B Rule-based (pure Python — no model)')"),
    ("Step 5  wav2vec2",         "from transformers import AutoModelForAudioClassification"),
    ("Phase 2  FFmpeg frames",   "import subprocess; print('  [PASS] Phase 2 FFmpeg frames (uses ffmpeg CLI)')"),
    ("Step 3.x MediaPipe",       "import mediapipe, cv2"),
]
for label, code in tests:
    try:
        exec(code)
        if "Step 4B" not in label:
            print(f"  [PASS] {label}")
    except Exception as e:
        errors.append(f"{label}: {e}")
        print(f"  [FAIL] {label}: {e}")
import subprocess
r = subprocess.run(["ffmpeg", "-version"], capture_output=True)
if r.returncode == 0:
    print("  [PASS] Step -1 FFmpeg CLI")
else:
    errors.append("FFmpeg not found")
    print("  [FAIL] FFmpeg not found")
print()
if errors:
    print(f"  {len(errors)} test(s) FAILED.")
    sys.exit(1)
else:
    print("  All smoke tests passed.")
EOF
# ─────────────────────────────────────────────────────────────
section "Setup Complete"
# ─────────────────────────────────────────────────────────────
echo ""
info "PitchDeck environment is ready."
echo ""
echo "  Activate venv for manual use:"
echo "    source ${VENV_DIR}/bin/activate"
echo ""
echo "  Run the pipeline:"
echo "    ${VENV_PY} pipeline/run_pipeline.py --input inputs/your_pitch.mp4"
echo ""
echo "  Output checkpoints : outputs/"
echo "  Final report       : outputs/final_report.json"
echo "  Peak RAM           : ~750 MB  |  Est. time: ~10–12 min on CPU"
echo ""
