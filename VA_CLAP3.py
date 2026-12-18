#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import numpy as np
import librosa
from transformers import pipeline


# ----------------------------
# Labels
# ----------------------------
MOOD_LABELS = [
    "calm relaxing audio",
    "peaceful serene audio",
    "sad melancholic audio",
    "happy uplifting audio",
    "energetic fast audio",
    "aggressive intense audio",
    "dark ominous audio",
    "tense dramatic audio",
]

# More balanced opposite pairs
VALENCE_PAIRS = [
    ("a pleasant uplifting sound", "an unpleasant gloomy sound"),
    ("a happy positive sound", "a sad negative sound"),
    ("a warm hopeful sound", "a dark hopeless sound"),
]

AROUSAL_PAIRS = [
    ("a fast energetic intense sound", "a calm relaxed soothing sound"),
    ("an aggressive exciting sound", "a slow gentle quiet sound"),
    ("a frantic loud sound", "a sleepy soft sound"),
]

MUSIC_LABELS = [
    "music",
    "singing",
    "musical instrument",
    "song",
    "melody",
]

NON_MUSIC_LABELS = [
    "environmental sound",
    "speech",
    "animal sound",
    "vehicle sound",
    "impact sound",
    "noise",
]



def classify_music_nonmusic(zs, audio_array: np.ndarray, sr: int):
    labels = MUSIC_LABELS + NON_MUSIC_LABELS
    out = zs_call(zs, audio_array, sr, labels)

    scores = {x["label"]: float(x["score"]) for x in out}

    music_score = max(scores.get(label, 0.0) for label in MUSIC_LABELS)
    non_music_score = max(scores.get(label, 0.0) for label in NON_MUSIC_LABELS)

    prediction = "music" if music_score >= non_music_score else "non_music"

    return {
        "audio_type": prediction,
        "music_score": round(music_score, 4),
        "non_music_score": round(non_music_score, 4),
        "music_margin": round(music_score - non_music_score, 4),
        "music_debug": sorted(
            [{"label": k, "score": round(v, 4)} for k, v in scores.items()],
            key=lambda x: x["score"],
            reverse=True,
        )[:8],
    }


def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def to_01(x: float) -> float:
    x = clamp(x, -1.0, 1.0)
    return (x + 1.0) / 2.0


def load_audio_np(audio_path: str, target_sr: int = 48000, max_seconds: float = 30.0):
    """Load audio into numpy float32 1D array."""
    y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    if max_seconds is not None:
        y = y[: int(target_sr * max_seconds)]
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return y, target_sr


def zs_call(zs, audio_array: np.ndarray, sr: int, labels: list[str]):
    """
    Compatibility wrapper:
    - First try ndarray + sampling_rate
    - Fallback to dict format
    """
    audio_array = np.asarray(audio_array, dtype=np.float32).reshape(-1)

    try:
        return zs(audio_array, candidate_labels=labels, sampling_rate=sr)
    except TypeError:
        pass

    try:
        return zs({"array": audio_array, "sampling_rate": sr}, candidate_labels=labels)
    except TypeError as e:
        raise TypeError(
            f"Could not call zero-shot pipeline with either ndarray or dict formats.\n"
            f"Last error: {e}"
        )


def topk_moods(zs, audio_array: np.ndarray, sr: int, k: int = 5):
    out = zs_call(zs, audio_array, sr, MOOD_LABELS)
    out = sorted(out, key=lambda x: x["score"], reverse=True)[:k]
    return [{"label": x["label"], "score": float(x["score"])} for x in out]


def compute_pair_score(zs, audio_array: np.ndarray, sr: int, positive_label: str, negative_label: str):
    """
    Compare one positive-vs-negative pair directly.
    Returns signed difference in [-1, 1] approximately.
    """
    out = zs_call(zs, audio_array, sr, [positive_label, negative_label])
    score_map = {x["label"]: float(x["score"]) for x in out}

    pos_score = score_map.get(positive_label, 0.0)
    neg_score = score_map.get(negative_label, 0.0)

    # Difference of two probabilities from same candidate set
    # lies in [-1, 1]
    return pos_score - neg_score, pos_score, neg_score


def compute_valence_arousal_improved(zs, audio_array: np.ndarray, sr: int):
    """
    Compute valence and arousal using averaged pairwise opposite comparisons.
    Also returns per-pair diagnostics.
    """
    valence_diffs = []
    valence_details = []

    for pos_label, neg_label in VALENCE_PAIRS:
        diff, pos_score, neg_score = compute_pair_score(zs, audio_array, sr, pos_label, neg_label)
        valence_diffs.append(diff)
        valence_details.append({
            "positive_label": pos_label,
            "negative_label": neg_label,
            "positive_score": round(pos_score, 4),
            "negative_score": round(neg_score, 4),
            "difference": round(diff, 4),
        })

    arousal_diffs = []
    arousal_details = []

    for high_label, low_label in AROUSAL_PAIRS:
        diff, high_score, low_score = compute_pair_score(zs, audio_array, sr, high_label, low_label)
        arousal_diffs.append(diff)
        arousal_details.append({
            "high_label": high_label,
            "low_label": low_label,
            "high_score": round(high_score, 4),
            "low_score": round(low_score, 4),
            "difference": round(diff, 4),
        })

    # Mean difference
    valence = float(np.mean(valence_diffs))
    arousal = float(np.mean(arousal_diffs))

    # Optional tiny dead-zone suppression for noisy near-zero values
    if abs(valence) < 0.05:
        valence = 0.0
    if abs(arousal) < 0.05:
        arousal = 0.0

    valence = clamp(valence, -1.0, 1.0)
    arousal = clamp(arousal, -1.0, 1.0)

    diagnostics = {
        "valence_pairs": valence_details,
        "arousal_pairs": arousal_details,
        "valence_pair_mean_abs_diff": round(float(np.mean(np.abs(valence_diffs))), 4),
        "arousal_pair_mean_abs_diff": round(float(np.mean(np.abs(arousal_diffs))), 4),
    }

    return valence, arousal, diagnostics


def va_to_style_prompt(valence: float, arousal: float) -> str:
    v = clamp(valence)
    a = clamp(arousal)

    parts = []

    # Arousal -> intensity / motion / contrast
    if a >= 0.6:
        parts += ["high contrast", "dramatic lighting", "dynamic composition"]
    elif a >= 0.2:
        parts += ["cinematic lighting", "moderate contrast"]
    elif a <= -0.2:
        parts += ["soft lighting", "gentle contrast", "calm composition"]
    else:
        parts += ["balanced lighting", "natural contrast"]

    # Valence -> palette / atmosphere
    if v <= -0.4:
        parts += ["cold color palette", "moody atmosphere", "bleak tone"]
    elif v < -0.1:
        parts += ["slightly muted colors", "uneasy atmosphere"]
    elif v < 0.4:
        parts += ["balanced colors", "natural mood"]
    else:
        parts += ["warm color palette", "vibrant colors", "uplifting mood"]

    return ", ".join(parts)


def va_to_edit_hints(valence: float, arousal: float):
    """
    Soft edit-oriented interpretation.
    This does NOT force a final emotion class.
    """
    v = clamp(valence)
    a = clamp(arousal)

    # Mood hint
    if a >= 0.5 and v <= -0.2:
        mood_hint = "tense dramatic"
        reaction_hint = "startled or alarmed"
    elif a >= 0.5 and v >= 0.2:
        mood_hint = "excited energetic"
        reaction_hint = "excited"
    elif a <= -0.2 and v <= -0.2:
        mood_hint = "melancholic subdued"
        reaction_hint = "sad or withdrawn"
    elif a <= -0.2 and v >= 0.2:
        mood_hint = "calm peaceful"
        reaction_hint = "relaxed"
    elif a >= 0.4 and -0.2 < v < 0.2:
        mood_hint = "alert intense"
        reaction_hint = "attentive"
    else:
        mood_hint = "neutral natural"
        reaction_hint = "neutral"

    return mood_hint, reaction_hint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="Path to audio file (.wav/.mp3)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max_seconds", type=float, default=30.0)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--model", default="laion/clap-htsat-unfused")
    args = ap.parse_args()

    audio_path = str(Path(args.audio))

    zs = pipeline(
    task="zero-shot-audio-classification",
    model=args.model,
    device=-1,
    local_files_only=True,
    )

    audio_array, sr = load_audio_np(audio_path, target_sr=48000, max_seconds=args.max_seconds)

    moods = topk_moods(zs, audio_array, sr, k=args.topk)
    valence, arousal, diagnostics = compute_valence_arousal_improved(zs, audio_array, sr)
    style = va_to_style_prompt(valence, arousal)
    mood_hint, reaction_hint = va_to_edit_hints(valence, arousal)
    music_info = classify_music_nonmusic(zs, audio_array, sr)

    result = {
        "file": Path(audio_path).name,
        "top_moods": moods,
        "valence": round(float(valence), 3),
        "arousal": round(float(arousal), 3),
        "valence_01": round(float(to_01(valence)), 3),
        "arousal_01": round(float(to_01(arousal)), 3),
        "style_prompt": style,
        "mood_hint": mood_hint,
        "reaction_hint": reaction_hint,
        "audio_type": music_info["audio_type"],
        "diagnostics": diagnostics,
    }

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=" * 70)
    print("File:", result["file"])
    print("Top moods:")
    for m in result["top_moods"]:
        print(f"  {m['label']:<26} {m['score']:.3f}")
    print(f"Valence: {result['valence']:+.3f} (V01={result['valence_01']:.3f})")
    print(f"Arousal:  {result['arousal']:+.3f} (A01={result['arousal_01']:.3f})")
    print("Mood hint:", result["mood_hint"])
    print("Reaction hint:", result["reaction_hint"])
    print("Style prompt:", result["style_prompt"])
    print("Music_non-music", result["audio_type"])


if __name__ == "__main__":
    main()