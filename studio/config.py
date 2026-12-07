from __future__ import annotations

import os
from pathlib import Path

BASALT_HOME = Path(__file__).resolve().parents[1]
STATE_DIR = Path(os.environ.get("BASALT_STATE_DIR", BASALT_HOME / ".basalt")).resolve()
LOG_DIR = STATE_DIR / "logs"
WEB_DIR = Path(__file__).resolve().parent / "web"

WORKSPACE = Path(os.environ.get("BASALT_WORKSPACE", BASALT_HOME.parent)).resolve()
MODEL_ROOT = Path(
    os.environ.get("BASALT_MODEL_ROOT", BASALT_HOME.parent / "qwen4-local")
).resolve()

# Keep the venv path itself: resolving the symlink loses pyvenv.cfg and the
# venv's site-packages.
MLX_PYTHON = Path(
    os.environ.get(
        "BASALT_MLX_PYTHON",
        MODEL_ROOT / "engines/mlx-venv/bin/python",
    )
)
MLX_PR_PATH = MODEL_ROOT / "engines/mlx-lm-pr/mlx-lm-refs-pull-2141-head"
LLAMA_SERVER = Path(
    os.environ.get(
        "BASALT_LLAMA_SERVER",
        MODEL_ROOT / "engines/llama.cpp/b12986/llama-b12986/llama-server",
    )
).resolve()

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = int(os.environ.get("BASALT_BACKEND_PORT", "8123"))
STUDIO_HOST = os.environ.get("BASALT_STUDIO_HOST", "127.0.0.1")
STUDIO_PORT = int(os.environ.get("BASALT_STUDIO_PORT", "19390"))

MODELS = [
    {
        "id": "mlx-4bit",
        "label": "Qwen4 35B · MLX 4-bit",
        "short": "MLX 4-bit",
        "backend": "mlx",
        "path": str(MODEL_ROOT / "models/mlx-4bit"),
        "size_gb": 32.2,
        "note": "Metal, low memory, fastest decode",
    },
    {
        "id": "q4km",
        "label": "Qwen4 35B · UD-Q4_K_M",
        "short": "Q4_K_M",
        "backend": "llama",
        "path": str(
            MODEL_ROOT
            / "models/gguf/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        ),
        "size_gb": 35.2,
        "note": "Mixed precision, stronger on hard STEM",
    },
]

DEFAULT_MODEL = "mlx-4bit"
DEFAULT_SYSTEM_PROMPT = (
    "You are Basalt, a local AI assistant running entirely on this Mac. "
    "Be direct, accurate and concise. When you are unsure, say so."
)

for directory in (STATE_DIR, LOG_DIR, WEB_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def model_by_id(model_id: str | None):
    if model_id is None:
        model_id = DEFAULT_MODEL
    for model in MODELS:
        if model["id"] == model_id:
            return model
    raise KeyError(model_id)