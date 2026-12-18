#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import time
from pathlib import Path
import requests
import numpy as np
import librosa

# PANNs inference
from panns_inference import AudioTagging

# -------------------------
# Auto-download helper files
# -------------------------
PANN_DIR = Path.home() / ".panns"
PANN_DIR.mkdir(parents=True, exist_ok=True)

CNN14_CKPT = PANN_DIR / "Cnn14_mAP=0.431.pth"
LABELS_CSV = PANN_DIR / "class_labels_indices.csv"

CNN14_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
LABELS_URL = "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv"


def _download(url: str, dst: Path, retries: int = 5, backoff_sec: int = 5):
    """Download with simple retry/backoff (helps with 429 rate limits)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        try:
            print(f"[download] {dst.name} (attempt {i+1}/{retries}) ...")
            r = requests.get(url, stream=True, timeout=120)
            if r.status_code == 429:
                raise RuntimeError("429 Too Many Requests (rate limited). Try again later or download manually.")
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            print(f"[download] saved -> {dst}")
            return
        except Exception as e:
            print(f"[download] failed: {e}")
            if i < retries - 1:
                time.sleep(backoff_sec * (i + 1))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts.")


def ensure_panns_assets():
    if not CNN14_CKPT.exists():
        _download(CNN14_URL, CNN14_CKPT)
    if not LABELS_CSV.exists():
        _download(LABELS_URL, LABELS_CSV)

    # panns_inference looks for this environment variable for labels in some setups
    os.environ["PANN_LABELS_CSV"] = str(LABELS_CSV)


# -------------------------
# Audio load
# -------------------------
def load_audio(path: Path, target_sr: int = 32000):
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    y = y / (np.max(np.abs(y)) + 1e-9)
    return y.astype(np.float32), target_sr


# -------------------------
# Windowing + aggregation
# -------------------------
def iter_windows(y: np.ndarray, sr: int, win_sec: float, hop_sec: float):
    win_len = int(win_sec * sr)
    hop_len = int(hop_sec * sr)
    if win_len <= 0 or hop_len <= 0:
        raise ValueError("win_sec and hop_sec must be > 0")

    n = len(y)

    # If audio is shorter than one window, just yield one padded window
    if n < win_len:
        w = np.pad(y, (0, win_len - n), mode="constant")
        yield w
        return

    for start in range(0, n - win_len + 1, hop_len):
        yield y[start:start + win_len]


def tag_file_windowed(
    tagger: AudioTagging,
    audio_path: Path,
    topk: int = 10,
    win_sec: float = 10.0,
    hop_sec: float = 10.0,
    prob_thresh: float = 0.15,
    presence_thresh: float = 0.4,
):
    """
    Windowed PANNs tagging:
      1) Split into windows (e.g., 10s)
      2) Run PANNs per-window
      3) Aggregate:
         - mean probability
         - presence ratio (#windows with prob>prob_thresh)/N
      4) Keep tags that are persistent (presence >= presence_thresh) and confident (mean>=prob_thresh)
    """
    y, sr = load_audio(audio_path, target_sr=32000)
    windows = list(iter_windows(y, sr, win_sec=win_sec, hop_sec=hop_sec))
    if not windows:
        return []

    probs_list = []
    for w in windows:
        clipwise_output, _ = tagger.inference(np.array([w], dtype=np.float32))
        probs_list.append(clipwise_output[0])

    all_probs = np.stack(probs_list, axis=0)  # (Nw, 527)

    mean_probs = all_probs.mean(axis=0)
    presence = (all_probs > prob_thresh).mean(axis=0)  # fraction of windows above threshold

    keep = np.where((mean_probs >= prob_thresh) & (presence >= presence_thresh))[0]

    # If nothing passes persistence filters, fall back to topk by mean (still stable-ish)
    if keep.size == 0:
        idx = np.argsort(-mean_probs)[:topk]
        return [(tagger.labels[i], float(mean_probs[i]), float(presence[i])) for i in idx]

    # Sort kept tags by mean prob
    kept = sorted(
        [(tagger.labels[i], float(mean_probs[i]), float(presence[i])) for i in keep],
        key=lambda x: -x[1],
    )
    return kept[:topk]


def main():
    ap = argparse.ArgumentParser(description="PANNs CNN14 AudioSet tagging with windowed aggregation (no torchaudio)")
    ap.add_argument("audio", nargs="+", help="Path(s) to audio files (.wav/.mp3)")
    ap.add_argument("--topk", type=int, default=10, help="Top-k tags to print")
    ap.add_argument("--win_sec", type=float, default=10.0, help="Window length in seconds (e.g., 10)")
    ap.add_argument("--hop_sec", type=float, default=10.0, help="Hop length in seconds (10=non-overlap, 5=50%% overlap)")
    ap.add_argument("--prob_thresh", type=float, default=0.15, help="Per-window probability threshold for presence")
    ap.add_argument("--presence_thresh", type=float, default=0.4, help="Min fraction of windows where tag is present")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Inference device")
    args = ap.parse_args()

    ensure_panns_assets()

    # Create tagger
    tagger = AudioTagging(checkpoint_path=str(CNN14_CKPT), device=args.device)

    for p in args.audio:
        audio_path = Path(p)
        if not audio_path.exists():
            print(f"[skip] Not found: {audio_path}")
            continue

        print("\n" + "=" * 70)
        print("File:", audio_path.name)
        print(f"Windowing: win={args.win_sec:.1f}s hop={args.hop_sec:.1f}s | "
              f"prob_thresh={args.prob_thresh:.2f} presence_thresh={args.presence_thresh:.2f}")

        tags = tag_file_windowed(
            tagger,
            audio_path,
            topk=args.topk,
            win_sec=args.win_sec,
            hop_sec=args.hop_sec,
            prob_thresh=args.prob_thresh,
            presence_thresh=args.presence_thresh,
        )

        # Print label + mean prob + presence ratio
        for label, mean_p, pres in tags:
            print(f"{label:<40s} mean={mean_p:.4f}  pres={pres:.2f}")


if __name__ == "__main__":
    main()
