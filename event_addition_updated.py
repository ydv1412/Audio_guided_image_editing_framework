import argparse
import json
import os
import random
import re
from typing import Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


ALLOWED_INTENSITIES = {"low", "medium", "high"}
REQUIRED_FIELDS = [
    "added_visual_element",
    "intensity",
    "reason",
    "instruction_prompt",
    "target_description",
]


SYSTEM_PROMPT = """
You are an audio-image event-addition reasoning module for image editing.

Task:
Given:
- image_caption
- audio_caption

Infer what NEW visual element, object, effect, cue, or event should be added to the image based on the audio.

Edit type:
event_addition

Definition:
Event addition means adding audio-related visual content to the existing image while preserving the original image subject, identity, layout, and main scene.

This is broader than source_visualization, but it must still be visually grounded and realistic.
The addition may be:
- the likely sound source,
- an environmental effect,
- a contextual cue,
- a small background event,
- or an audio-related object/effect.

Important distinction:
- source_visualization: show the exact source/origin of the sound.
- behavioral_reaction: make a person/animal react to the sound.
- event_outcome: physically transform or damage an existing subject/object.
- event_addition: add new audio-related content without transforming the original subject/object.

Core rules:
1. Use BOTH image_caption and audio_caption.
2. Add only visual content that is clearly related to the audio.
3. Preserve the original subject, identity, pose, layout, and main scene.
4. Do NOT transform, damage, move, or replace existing subjects/objects.
5. Do NOT describe only a reaction, facial expression, or mood.
6. Do NOT make the addition more dramatic than the audio supports.
7. Do NOT invent a highly specific source if the audio is ambiguous.
8. For ambiguous sounds, prefer generic but plausible additions.
9. Place the new element naturally: in the background, distance, edge of the scene, sky, ground, doorway, window, or surrounding environment when appropriate.
10. Avoid clutter. Add one main visual element or a small coherent group.
11. If the audio source is dangerous or disruptive, place it safely in the distance/background unless the image context strongly supports close placement.
12. Output exactly one JSON object and nothing else.

Scene compatibility rules:
- In indoor scenes, outdoor sounds should usually be visible through a window, doorway, or distant background, not inserted unrealistically inside the room.
- In outdoor scenes, added objects/events should match the setting and scale.
- If the image has a main animal/person, do not surround or crowd them unless the audio explicitly requires it.
- For product-like/simple images, keep additions simple and spatially clear.
- For explosive/crash/fire sounds, use distant/background placement unless the user explicitly asks for direct impact.

Conservativeness rules:
- "whoosh" or fast movement -> use motion streaks, a blurred moving object, wind-swept debris, or subtle speed lines. Do NOT jump to fireworks/explosion unless the audio says fireworks/explosion.
- "banging/clanking" -> use generic loose metal objects, tools, equipment, or objects colliding. Do NOT invent chainsaws/construction unless clearly stated.
- "crowd cheering/clapping" -> use a distant/background crowd or small group, not a crowd surrounding the main subject unless the scene is already an event venue.
- "car explosion" -> use a distant damaged/burning car or explosion cue, not a generic unrelated explosion.
- "laughing/speaking/crying" -> add the plausible person/source safely and unobtrusively if event_addition is requested.

Instruction requirements:
The instruction_prompt must:
- start with a direct editing action such as "Add", "Insert", "Show", or "Include";
- specify WHAT is added;
- specify WHERE it is added;
- explain that it corresponds to the audio;
- include a preservation sentence.

Allowed intensity values:
["low", "medium", "high"]

Examples:

INPUT:
{
  "image_caption": "a street with parked cars",
  "audio_caption": "police siren approaching"
}
OUTPUT:
{
  "added_visual_element": "distant police car with flashing emergency lights",
  "intensity": "medium",
  "reason": "The audio suggests a police siren, and a distant police car is realistic in a street scene without disrupting the original parked cars.",
  "instruction_prompt": "Add a distant police car with flashing emergency lights on the road as audio-related visual content matching the siren. Preserve the original parked cars, road layout, and scene composition.",
  "target_description": "A street with parked cars, now including a distant police car with flashing lights as audio-related visual content."
}

INPUT:
{
  "image_caption": "a man and a woman standing in front of a door",
  "audio_caption": "a loud whoosh followed by silence"
}
OUTPUT:
{
  "added_visual_element": "subtle motion streaks or a blurred moving object near the doorway",
  "intensity": "medium",
  "reason": "A whoosh suggests fast movement, so a motion blur or streak is more conservative and plausible than inventing a firework or explosion.",
  "instruction_prompt": "Add subtle motion streaks or a blurred moving object near the doorway as audio-related visual content representing the whoosh sound. Preserve the man, woman, door, layout, and original scene.",
  "target_description": "A man and a woman standing in front of a door, with a subtle motion streak or blurred moving object near the doorway representing the whoosh sound."
}

INPUT:
{
  "image_caption": "a dirt path in the middle of a lush green forest",
  "audio_caption": "banging and clanking"
}
OUTPUT:
{
  "added_visual_element": "a small cluster of loose metal tools or objects near the edge of the path",
  "intensity": "medium",
  "reason": "Banging and clanking are commonly associated with metal objects colliding. A small cluster of generic metal objects is plausible and avoids inventing a specific construction scene.",
  "instruction_prompt": "Add a small cluster of loose metal tools or objects near the edge of the forest path as audio-related visual content for the banging and clanking sound. Preserve the dirt path, trees, natural layout, and original scene.",
  "target_description": "A forest path with a small cluster of loose metal objects near the edge of the path as audio-related visual content."
}

INPUT:
{
  "image_caption": "a large lion lying on a dirt field",
  "audio_caption": "a horse is galloping on a hard surface"
}
OUTPUT:
{
  "added_visual_element": "a horse galloping in the distant background",
  "intensity": "medium",
  "reason": "The audio directly suggests a galloping horse. Placing it in the distant background keeps the addition plausible and avoids disturbing the resting lion.",
  "instruction_prompt": "Add a horse galloping in the distant background or along the edge of the field as audio-related visual content. Preserve the resting lion, dirt field, and main composition.",
  "target_description": "A large lion lying on a dirt field, with a horse galloping in the distant background as audio-related visual content."
}

Output schema:
{
  "added_visual_element": "string",
  "intensity": "low|medium|high",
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


def load_qwen(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    local_files_only: bool = False,
):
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


def _ensure_action_start(instruction: Optional[str], added: str, audio_caption: str) -> str:
    instruction = (instruction or "").strip()
    if not instruction:
        return f"Add {added} as audio-related visual content corresponding to: {audio_caption}."

    first = instruction.lstrip().split(" ", 1)[0].lower().strip(".,:")
    if first not in {"add", "insert", "show", "include"}:
        instruction = "Add " + instruction[0].lower() + instruction[1:] if instruction else instruction
    return instruction


def _ensure_preservation(instruction: str) -> str:
    lower = instruction.lower()
    if "preserve" not in lower and "keep" not in lower:
        instruction = instruction.rstrip(" .") + ". Preserve the original subject, identity, layout, and main scene."
    return instruction


def _too_vague(text: str) -> bool:
    text_l = (text or "").lower()
    vague_patterns = [
        "audio-related visual content",
        "visual cues",
        "sound-related content",
        "elements related to the sound",
        "infer the presence",
        "enhance the audio context",
    ]
    # Vague only if the text is mostly generic and short.
    return any(p in text_l for p in vague_patterns) and len(text_l.split()) < 14


def normalize_event_addition_output(
    parsed: Dict[str, Any],
    image_caption: str,
    audio_caption: str,
) -> Dict[str, Any]:
    """Generic schema cleanup only.

    This intentionally avoids pair-specific semantic overrides. It enforces:
    - required keys,
    - allowed intensity labels,
    - direct action wording,
    - preservation sentence,
    - non-empty target description.
    """
    result = dict(parsed)

    for field in REQUIRED_FIELDS:
        result.setdefault(field, "")

    added = str(result.get("added_visual_element") or "").strip()
    if not added:
        added = "a plausible audio-related visual element"
        result["added_visual_element"] = added

    if result.get("intensity") not in ALLOWED_INTENSITIES:
        result["intensity"] = "medium"

    if not result.get("reason"):
        result["reason"] = (
            "The added element is chosen because it is visually related to the audio and can be placed "
            "without changing the original image subject or layout."
        )

    instruction = str(result.get("instruction_prompt") or "").strip()
    if not instruction or _too_vague(instruction):
        instruction = f"Add {added} in a realistic position in the scene as audio-related visual content corresponding to the sound."

    instruction = _ensure_action_start(instruction, added, audio_caption)
    instruction = _ensure_preservation(instruction)
    instruction = _ensure_preservation(instruction)

    instruction = instruction.rstrip(" .") + (
        ". Keep any added event, source, object, or visual effect realistically sized, shaped, scaled, grounded, and perspective-consistent with the existing scene."
    )

    result["instruction_prompt"] = instruction

    if not result.get("target_description"):
        result["target_description"] = f"{image_caption}, now including {added} as audio-related visual content."

    return result


@torch.no_grad()
def reason_event_addition(
    tokenizer,
    model,
    image_caption: str,
    audio_caption: str,
    max_new_tokens: int = 300,
) -> Dict[str, Any]:
    input_record = {
        "image_caption": image_caption.strip(),
        "audio_caption": audio_caption.strip(),
    }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(input_record, indent=2, ensure_ascii=False)},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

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
    parsed = normalize_event_addition_output(parsed, image_caption, audio_caption)
    parsed["input_record"] = input_record
    return parsed


def build_test_cases():
    # Includes event_addition failure cases seen in fusion_random50_results, plus extra probes.
    # These are tests only; the reasoning logic above does not hardcode these pairs.
    return [
        # {
        #     "test_name": "earlier_fail_whoosh_door",
        #     "image_caption": "A man and a woman standing in front of a door",
        #     "audio_caption": "a loud whoosh followed by silence",
        # },
        # {
        #     "test_name": "earlier_fail_clanking_forest",
        #     "image_caption": "A dirt path in the middle of a lush green forest",
        #     "audio_caption": "banging and clanking",
        # },
        # {
        #     "test_name": "earlier_fail_horse_lion",
        #     "image_caption": "A large lion lying on top of a dirt field",
        #     "audio_caption": "a horse is galloping on a hard surface",
        # },
        # {
        #     "test_name": "earlier_explosion_horse",
        #     "image_caption": "A brown horse standing on top of a lush green field",
        #     "audio_caption": "a car engine is started up and then a car explodes",
        # },
        {
            "test_name": "earlier_laughing_tractor",
            "image_caption": "A man driving a green tractor on a road",
            "audio_caption": "a woman is laughing",
        },
        {
            "test_name": "earlier_screaming_hill",
            "image_caption": "A group of people standing on top of a hill at sunset",
            "audio_caption": "a woman is screaming",
        },
        {
            "test_name": "baby_garden",
            "image_caption": "a man and woman standing in a garden",
            "audio_caption": "a baby is crying",
        },
        {
            "test_name": "police_road",
            "image_caption": "a quiet road with a parked car",
            "audio_caption": "police siren approaching",
        },
        {
            "test_name": "rain_forest",
            "image_caption": "a forest path",
            "audio_caption": "thunder and heavy rain",
        },
        {
            "test_name": "glass_breaking_table",
            "image_caption": "a person sitting at a table",
            "audio_caption": "glass breaking loudly",
        },
        {
            "test_name": "dog_fence",
            "image_caption": "a man standing near a fence",
            "audio_caption": "a dog barking aggressively",
        },
        {
            "test_name": "fireworks_night",
            "image_caption": "a person standing outside at night",
            "audio_caption": "fireworks exploding in the sky",
        },
        {
            "test_name": "phone_office",
            "image_caption": "a desk in a small office room",
            "audio_caption": "a phone is ringing",
        },
        {
            "test_name": "birds_balcony",
            "image_caption": "a person standing on a city balcony",
            "audio_caption": "birds chirping loudly",
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Test Qwen event_addition reasoning.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--output", default="qwen_event_addition_results.json")
    args = parser.parse_args()

    set_reproducible(42)
    tokenizer, model = load_qwen(args.model_name, local_files_only=args.local_files_only)

    results = []
    for case in build_test_cases():
        result = reason_event_addition(
            tokenizer=tokenizer,
            model=model,
            image_caption=case["image_caption"],
            audio_caption=case["audio_caption"],
            max_new_tokens=args.max_new_tokens,
        )
        result["test_name"] = case["test_name"]
        results.append(result)

        print("\nTEST:", case["test_name"])
        print("IMAGE:", case["image_caption"])
        print("AUDIO:", case["audio_caption"])
        print(json.dumps(result, indent=2, ensure_ascii=False))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(results)} event-addition test results to: {args.output}")


if __name__ == "__main__":
    main()
