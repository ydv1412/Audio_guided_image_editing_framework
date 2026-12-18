"""Local execution settings; config.local.json is ignored by Git."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL_CONFIG = ROOT / "config.local.json"
SETTINGS = json.loads(LOCAL_CONFIG.read_text(encoding="utf-8")) if LOCAL_CONFIG.exists() else {}

def setting(name, default=""):
    return SETTINGS.get(name, default)

PY_MML = setting("python_mml", sys.executable)
PY_FLORENCE = setting("python_florence", sys.executable)
WORKDIR_MML = str(ROOT)
WORKDIR_FLORENCE = str(ROOT)
WAVCAPS_DIR = setting("wavcaps_captioning_dir")
WAVCAPS_CKPT = setting("wavcaps_checkpoint")
FLORENCE_SCRIPT = str(ROOT / "Florance2_captioning.py")
WAVCAPS_SCRIPT = str(ROOT / "wavcaps_caption.py")
PANNS_SCRIPT = str(ROOT / "panns_tags.py")
VA_SCRIPT = str(ROOT / "VA_CLAP3.py")
QWEN_LOCAL_ONLY = bool(setting("qwen_local_files_only", False))

def wavcaps_workdir():
    if not WAVCAPS_DIR or not (Path(WAVCAPS_DIR) / "models" / "bart_captioning.py").is_file():
        raise ValueError("Set wavcaps_captioning_dir in config.local.json to your existing WavCaps captioning folder.")
    if not WAVCAPS_CKPT or not Path(WAVCAPS_CKPT).is_file():
        raise ValueError("Set wavcaps_checkpoint in config.local.json to your captioning checkpoint.")
    return str(Path(WAVCAPS_DIR).resolve())
