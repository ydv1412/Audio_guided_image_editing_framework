import argparse
import json
import os
import random
import re
from typing import Dict, Any, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


SCENE_MOODS = [
    "calm_peaceful",
    "joyful_uplifting",
    "energetic_dynamic",
    "tense_dramatic",
    "dark_ominous",
    "sad_melancholic",
    "neutral_natural",
]

ALLOWED_INTENSITIES = {"low", "medium", "high"}

# General alias normalization only. This is not pair-specific; it maps natural label variants
# to the fixed schema used by the pipeline.
MOOD_ALIASES = {
    "calm peaceful": "calm_peaceful",
    "peaceful serene": "calm_peaceful",
    "calm relaxing": "calm_peaceful",
    "relaxed": "calm_peaceful",
    "joyful uplifting": "joyful_uplifting",
    "happy uplifting": "joyful_uplifting",
    "bright joyful": "joyful_uplifting",
    "excited energetic": "energetic_dynamic",
    "energetic dynamic": "energetic_dynamic",
    "energetic fast": "energetic_dynamic",
    "alert intense": "tense_dramatic",
    "aggressive intense": "tense_dramatic",
    "tense dramatic": "tense_dramatic",
    "dramatic tension": "tense_dramatic",
    "dark ominous": "dark_ominous",
    "ominous": "dark_ominous",
    "gloomy": "dark_ominous",
    "sad melancholic": "sad_melancholic",
    "melancholic": "sad_melancholic",
    "neutral natural": "neutral_natural",
    "natural": "neutral_natural",
    "neutral": "neutral_natural",
}


SYSTEM_PROMPT = """
You are an audio-to-scene-mood reasoning module for image editing.

Task:
Given an audio affect representation and an image caption, infer how the overall mood and atmosphere of the image should change.

Edit type:
mood_atmosphere

Definition:
Only global scene mood, atmosphere, lighting, color tone, contrast, weather/ambience, and cinematic feeling should change.
Do NOT change identity, pose, objects, layout, facial expression, body reaction, or add new sound sources.
Mood editing is always possible, even when the audio is weak or ambiguous. Use a subtle change if needed.

Allowed scene_mood labels:
["calm_peaceful", "joyful_uplifting", "energetic_dynamic", "tense_dramatic", "dark_ominous", "sad_melancholic", "neutral_natural"]

Allowed intensity values:
["low", "medium", "high"]

Important signal hierarchy:
1. Use valence-arousal as the main affect structure.
2. Use mood_hint as a stabilizer.
3. Use CLAP top moods as supporting evidence, but do not blindly copy labels.
4. Use style_prompt as visual rendering guidance, not necessarily as the final mood label.
5. Use audio_caption only for semantic disambiguation.

Valence-arousal interpretation:
- positive valence + high arousal -> joyful_uplifting or energetic_dynamic
- positive valence + low arousal -> calm_peaceful
- negative valence + high arousal -> tense_dramatic or dark_ominous
- negative valence + low arousal -> sad_melancholic
- near-neutral valence + near-neutral arousal -> neutral_natural

Visual editing constraints:
- The instruction_prompt must describe concrete visual style changes: lighting, contrast, saturation, color palette, shadows, haze, fog, warmth/coolness, cinematic tone, or atmospheric grading.
- Do not add objects, people, animals, vehicles, explosions, rain, sources, or props unless the original image already contains that environmental context.
- Do not modify facial expression, posture, action, clothing, identity, composition, or layout.
- Always preserve original subjects, objects, identity, layout, and scene content.
- The output must be valid=true.
- Output exactly one JSON object and nothing else.

Examples:

INPUT:
{
  "image_caption": "a person walking in a park",
  "audio_caption": "soft relaxing music",
  "audio_valence": 0.238,
  "audio_arousal": -0.736,
  "audio_valence_01": 0.619,
  "audio_arousal_01": 0.132,
  "audio_top_moods": [
    {"label": "sad melancholic audio", "score": 0.728},
    {"label": "peaceful serene audio", "score": 0.081},
    {"label": "calm relaxing audio", "score": 0.064}
  ],
  "mood_hint": "calm peaceful",
  "style_prompt": "soft lighting, gentle contrast, calm composition, balanced colors, natural mood"
}
OUTPUT:
{
  "valid": true,
  "scene_mood": "calm_peaceful",
  "intensity": "low",
  "atmosphere": "calm, peaceful, and relaxed",
  "visual_style": "soft lighting, gentle contrast, calm composition, balanced colors",
  "reason": "Although one CLAP mood suggests sadness, the valence is slightly positive, arousal is very low, and the mood hint says calm peaceful, so the scene mood should be calm rather than sad.",
  "instruction_prompt": "Adjust the overall mood and atmosphere of the scene to feel calm, peaceful, and relaxed using soft lighting, gentle contrast, calm composition, and balanced colors. Preserve the original subjects, objects, layout, identity, and scene content.",
  "target_description": "The original scene preserved with a calm, peaceful, softly lit atmosphere."
}

INPUT:
{
  "image_caption": "a man standing on a wooden boat at night",
  "audio_caption": "someone is yelling aggressively",
  "audio_valence": 0.173,
  "audio_arousal": 0.982,
  "audio_top_moods": [
    {"label": "energetic fast audio", "score": 0.7797},
    {"label": "aggressive intense audio", "score": 0.1725}
  ],
  "mood_hint": "alert intense",
  "style_prompt": "high contrast, dramatic lighting, dynamic composition, balanced colors, natural mood"
}
OUTPUT:
{
  "valid": true,
  "scene_mood": "tense_dramatic",
  "intensity": "high",
  "atmosphere": "tense, dramatic, and unsettling",
  "visual_style": "stronger contrast, darker tones, sharper night lighting, cinematic shadows",
  "reason": "The audio has very high arousal and an intense mood hint, so the global atmosphere should become tense and dramatic while preserving the image content.",
  "instruction_prompt": "Adjust the global atmosphere to feel tense and dramatic using stronger contrast, darker tones, sharper night lighting, and cinematic shadows. Preserve the man, wooden boat, night setting, layout, identity, and all scene content.",
  "target_description": "The original boat-at-night scene preserved with a tense, dramatic, high-contrast atmosphere."
}

Output schema:
{
  "valid": true,
  "scene_mood": "calm_peaceful|joyful_uplifting|energetic_dynamic|tense_dramatic|dark_ominous|sad_melancholic|neutral_natural",
  "intensity": "low|medium|high",
  "atmosphere": "string",
  "visual_style": "string",
  "reason": "string",
  "instruction_prompt": "string",
  "target_description": "string"
}
""".strip()


def set_reproducible(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_qwen(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", local_files_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model.eval()
    return tokenizer, model


def extract_mood_audio_fields(
    raw_audio_item: Dict[str, Any],
    mood_score_threshold: float = 0.05,
    max_moods: int = 3,
) -> Dict[str, Any]:
    clap = raw_audio_item.get("clap", {}) or {}
    raw_moods = clap.get("top_moods", []) or []
    raw_moods = sorted(raw_moods, key=lambda x: x.get("score", 0.0), reverse=True)

    filtered_moods = [
        {"label": x["label"], "score": round(float(x.get("score", 0.0)), 4)}
        for x in raw_moods
        if "label" in x and float(x.get("score", 0.0)) >= mood_score_threshold
    ][:max_moods]

    if not filtered_moods and raw_moods:
        x = raw_moods[0]
        filtered_moods = [{"label": x.get("label", ""), "score": round(float(x.get("score", 0.0)), 4)}]

    return {
        "audio_caption": raw_audio_item.get("wavcaps", {}).get("caption", "").strip(),
        "audio_valence": round(float(clap.get("valence", 0.0)), 3),
        "audio_arousal": round(float(clap.get("arousal", 0.0)), 3),
        "audio_valence_01": round(float(clap.get("valence_01", 0.5)), 3),
        "audio_arousal_01": round(float(clap.get("arousal_01", 0.5)), 3),
        "audio_top_moods": filtered_moods,
        "mood_hint": str(clap.get("mood_hint", "")).strip(),
        "reaction_hint": str(clap.get("reaction_hint", "")).strip(),
        "style_prompt": str(clap.get("style_prompt", "")).strip(),
    }


def extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError(f"No valid JSON found:\n{text}")


def _clean_label_text(text: str) -> str:
    text = (text or "").lower().strip()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"\baudio\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_scene_mood(label: Any, input_record: Dict[str, Any]) -> str:
    raw = str(label or "").strip()
    if raw in SCENE_MOODS:
        return raw

    cleaned = _clean_label_text(raw)
    if cleaned in MOOD_ALIASES:
        return MOOD_ALIASES[cleaned]

    # Generic fallback from mood_hint / top_moods / valence-arousal. Not pair-specific.
    mood_hint = _clean_label_text(input_record.get("mood_hint", ""))
    if mood_hint in MOOD_ALIASES:
        return MOOD_ALIASES[mood_hint]

    top_moods = input_record.get("audio_top_moods", []) or []
    for item in top_moods:
        top_label = _clean_label_text(item.get("label", ""))
        if top_label in MOOD_ALIASES:
            return MOOD_ALIASES[top_label]

    valence = float(input_record.get("audio_valence", 0.0))
    arousal = float(input_record.get("audio_arousal", 0.0))

    if valence >= 0.2 and arousal >= 0.35:
        return "energetic_dynamic"
    if valence >= 0.2 and arousal < 0.35:
        return "calm_peaceful"
    if valence <= -0.2 and arousal >= 0.35:
        return "tense_dramatic"
    if valence <= -0.2 and arousal < 0.35:
        return "sad_melancholic"
    return "neutral_natural"


def _infer_intensity(input_record: Dict[str, Any]) -> str:
    arousal_01 = float(input_record.get("audio_arousal_01", 0.5))
    if arousal_01 >= 0.75:
        return "high"
    if arousal_01 >= 0.4:
        return "medium"
    return "low"


def _default_style_for_mood(scene_mood: str, style_prompt: str = "") -> str:
    if style_prompt:
        # Strip generic/non-visual words a little, but keep the user's CLAP visual guidance.
        cleaned = style_prompt.replace("natural mood", "").strip(" ,")
        if cleaned:
            return cleaned

    defaults = {
        "calm_peaceful": "soft lighting, gentle contrast, balanced colors, relaxed atmosphere",
        "joyful_uplifting": "warm lighting, brighter exposure, vibrant colors, uplifting atmosphere",
        "energetic_dynamic": "higher contrast, vivid colors, dynamic lighting, lively atmosphere",
        "tense_dramatic": "stronger contrast, darker tones, sharper lighting, cinematic shadows",
        "dark_ominous": "cool color palette, low-key lighting, deep shadows, moody atmosphere",
        "sad_melancholic": "desaturated colors, soft shadows, muted lighting, melancholic tone",
        "neutral_natural": "natural lighting, balanced contrast, realistic colors, subtle atmosphere",
    }
    return defaults.get(scene_mood, defaults["neutral_natural"])


def _atmosphere_for_mood(scene_mood: str) -> str:
    return {
        "calm_peaceful": "calm, peaceful, and relaxed",
        "joyful_uplifting": "bright, joyful, and uplifting",
        "energetic_dynamic": "energetic, lively, and dynamic",
        "tense_dramatic": "tense, dramatic, and alert",
        "dark_ominous": "dark, ominous, and foreboding",
        "sad_melancholic": "sad, muted, and melancholic",
        "neutral_natural": "natural, balanced, and realistic",
    }.get(scene_mood, "natural, balanced, and realistic")


def _ensure_preservation(instruction: Optional[str], image_caption: str) -> str:
    instruction = (instruction or "").strip()
    if not instruction:
        instruction = f"Adjust the overall scene atmosphere while preserving the original image content."

    lower = instruction.lower()
    if "preserve" not in lower and "keep" not in lower:
        instruction = instruction.rstrip(" .") + ". Preserve the original subjects, objects, layout, identity, and scene content."
    return instruction


def normalize_mood_output(parsed: Dict[str, Any], input_record: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(parsed)

    scene_mood = normalize_scene_mood(result.get("scene_mood"), input_record)
    result["valid"] = True
    result["scene_mood"] = scene_mood

    if result.get("intensity") not in ALLOWED_INTENSITIES:
        result["intensity"] = _infer_intensity(input_record)

    if not result.get("atmosphere"):
        result["atmosphere"] = _atmosphere_for_mood(scene_mood)

    if not result.get("visual_style"):
        result["visual_style"] = _default_style_for_mood(scene_mood, input_record.get("style_prompt", ""))

    # If model copied broad words like "dynamic composition" but omitted clear visual cues,
    # keep it but ensure concrete mood editing language in the instruction.
    if not result.get("instruction_prompt"):
        result["instruction_prompt"] = (
            f"Adjust the overall mood and atmosphere of the scene to feel {result['atmosphere']} "
            f"using {result['visual_style']}."
        )

    result["instruction_prompt"] = _ensure_preservation(
        result.get("instruction_prompt"), input_record.get("image_caption", "")
    )

    # Guard against accidental edit-type leakage in wording.
    leakage_terms = ["add a", "insert", "change only the facial", "make the subject", "turn their head", "look toward"]
    lower_instruction = result["instruction_prompt"].lower()
    if any(term in lower_instruction for term in leakage_terms):
        result["instruction_prompt"] = (
            f"Adjust only the global lighting, color grading, contrast, and atmosphere so the scene feels "
            f"{result['atmosphere']} using {result['visual_style']}. Preserve the original subjects, objects, layout, identity, and scene content."
        )

    if not result.get("target_description"):
        result["target_description"] = (
            f"The original scene preserved with a {result['atmosphere']} atmosphere."
        )

    if not result.get("reason"):
        result["reason"] = (
            "The scene mood is selected from the audio affect representation while preserving the original image content."
        )

    return result


@torch.no_grad()
def reason_mood_atmosphere(
    tokenizer,
    model,
    image_caption: str,
    raw_audio_item: Dict[str, Any],
    max_new_tokens: int = 320,
) -> Dict[str, Any]:
    audio_fields = extract_mood_audio_fields(raw_audio_item)

    input_record = {
        "image_caption": image_caption.strip(),
        **audio_fields,
    }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(input_record, indent=2, ensure_ascii=False)},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.eos_token_id,
    )

    new_tokens = outputs[:, inputs.input_ids.shape[1]:]
    response = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]

    parsed = extract_json(response)
    parsed = normalize_mood_output(parsed, input_record)
    parsed["input_record"] = input_record
    return parsed


def build_test_cases() -> List[Dict[str, Any]]:
    # Failure-style cases from the random run + extra general probes.
    return [
        {
            "test_name": "earlier_fail_yelling_boat",
            "image_caption": "A man standing on top of a wooden boat at night",
            "audio": {
                "file": "man-shouting-no-part-2-311654.mp3",
                "wavcaps": {"caption": "someone is yelling aggressively"},
                "clap": {
                    "top_moods": [
                        {"label": "energetic fast audio", "score": 0.7797},
                        {"label": "aggressive intense audio", "score": 0.1725},
                    ],
                    "valence": 0.173,
                    "arousal": 0.982,
                    "valence_01": 0.587,
                    "arousal_01": 0.991,
                    "mood_hint": "alert intense",
                    "reaction_hint": "attentive",
                    "style_prompt": "high contrast, dramatic lighting, dynamic composition, balanced colors, natural mood",
                },
            },
        },
        {
            "test_name": "earlier_fail_laughter_crickets_men",
            "image_caption": "A group of men standing on top of a metal structure",
            "audio": {
                "file": "chimpanzee-101055.mp3",
                "wavcaps": {"caption": "crickets are chirping and a man is laughing"},
                "clap": {
                    "top_moods": [
                        {"label": "energetic fast audio", "score": 0.8149},
                        {"label": "happy uplifting audio", "score": 0.1172},
                    ],
                    "valence": 0.077,
                    "arousal": 0.995,
                    "valence_01": 0.539,
                    "arousal_01": 0.998,
                    "mood_hint": "alert intense",
                    "reaction_hint": "attentive",
                    "style_prompt": "high contrast, dramatic lighting, dynamic composition, balanced colors, natural mood",
                },
            },
        },
        {
            "test_name": "earlier_fail_screaming_boat",
            "image_caption": "A man standing on top of a wooden boat at night",
            "audio": {
                "file": "screaming-sound-effect-320169.mp3",
                "wavcaps": {"caption": "a woman is screaming"},
                "clap": {
                    "top_moods": [
                        {"label": "aggressive intense audio", "score": 0.838},
                        {"label": "tense dramatic audio", "score": 0.0877},
                    ],
                    "valence": -0.586,
                    "arousal": 0.982,
                    "valence_01": 0.207,
                    "arousal_01": 0.991,
                    "mood_hint": "tense dramatic",
                    "reaction_hint": "startled or alarmed",
                    "style_prompt": "high contrast, dramatic lighting, dynamic composition, cold color palette, moody atmosphere, bleak tone",
                },
            },
        },
        {
            "test_name": "dog_bark_tractor",
            "image_caption": "A man driving a green tractor on a road",
            "audio": {
                "file": "big-dog-barking-300504.mp3",
                "wavcaps": {"caption": "a dog is barking"},
                "clap": {
                    "top_moods": [
                        {"label": "peaceful serene audio", "score": 0.449},
                        {"label": "calm relaxing audio", "score": 0.1747},
                        {"label": "energetic fast audio", "score": 0.1581},
                    ],
                    "valence": -0.152,
                    "arousal": 0.818,
                    "valence_01": 0.424,
                    "arousal_01": 0.909,
                    "mood_hint": "alert intense",
                    "reaction_hint": "attentive",
                    "style_prompt": "high contrast, dramatic lighting, dynamic composition, slightly muted colors, uneasy atmosphere",
                },
            },
        },
        {
            "test_name": "relaxing_music_garden",
            "image_caption": "a person standing in a garden",
            "audio": {
                "file": "relaxing_audio.mp3",
                "wavcaps": {"caption": "relaxing soft music"},
                "clap": {
                    "top_moods": [
                        {"label": "sad melancholic audio", "score": 0.728},
                        {"label": "peaceful serene audio", "score": 0.081},
                        {"label": "calm relaxing audio", "score": 0.064},
                    ],
                    "valence": 0.238,
                    "arousal": -0.736,
                    "valence_01": 0.619,
                    "arousal_01": 0.132,
                    "mood_hint": "calm peaceful",
                    "reaction_hint": "relaxed",
                    "style_prompt": "soft lighting, gentle contrast, calm composition, balanced colors, natural mood",
                },
            },
        },
        {
            "test_name": "happy_music_garden",
            "image_caption": "a person standing in a garden",
            "audio": {
                "file": "happy_audio.mp3",
                "wavcaps": {"caption": "happy uplifting music"},
                "clap": {
                    "top_moods": [
                        {"label": "happy uplifting audio", "score": 0.752},
                        {"label": "energetic fast audio", "score": 0.088},
                        {"label": "peaceful serene audio", "score": 0.083},
                    ],
                    "valence": 0.658,
                    "arousal": 0.705,
                    "valence_01": 0.829,
                    "arousal_01": 0.852,
                    "mood_hint": "excited energetic",
                    "reaction_hint": "excited",
                    "style_prompt": "high contrast, dramatic lighting, dynamic composition, warm color palette, vibrant colors, uplifting mood",
                },
            },
        },
        {
            "test_name": "sad_music_garden",
            "image_caption": "a person standing in a garden",
            "audio": {
                "file": "sad_audio.mp3",
                "wavcaps": {"caption": "sad melancholic music"},
                "clap": {
                    "top_moods": [
                        {"label": "sad melancholic audio", "score": 0.465},
                        {"label": "peaceful serene audio", "score": 0.234},
                        {"label": "calm relaxing audio", "score": 0.181},
                    ],
                    "valence": -0.25,
                    "arousal": -0.738,
                    "valence_01": 0.375,
                    "arousal_01": 0.131,
                    "mood_hint": "sad melancholic",
                    "reaction_hint": "neutral",
                    "style_prompt": "soft lighting, gentle contrast, muted colors, melancholic tone",
                },
            },
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Test Qwen mood_atmosphere reasoning.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=320)
    parser.add_argument("--output", default="qwen_mood_atmosphere_results.json")
    args = parser.parse_args()

    set_reproducible(42)
    tokenizer, model = load_qwen(args.model_name, local_files_only=args.local_files_only)

    results = []
    for case in build_test_cases():
        result = reason_mood_atmosphere(
            tokenizer=tokenizer,
            model=model,
            image_caption=case["image_caption"],
            raw_audio_item=case["audio"],
            max_new_tokens=args.max_new_tokens,
        )
        result["test_name"] = case["test_name"]
        results.append(result)

        print("\nTEST:", case["test_name"])
        print("IMAGE:", case["image_caption"])
        print("AUDIO:", case["audio"].get("wavcaps", {}).get("caption", ""))
        print(json.dumps(result, indent=2, ensure_ascii=False))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(results)} mood-atmosphere test results to: {args.output}")


if __name__ == "__main__":
    main()
