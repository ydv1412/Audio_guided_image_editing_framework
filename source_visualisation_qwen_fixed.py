"""
source_visualisation_qwen_updated.py

General source-visualization reasoning module for audio-conditioned image editing.

Goal:
Given an image caption and an audio caption, infer the most plausible visible source
of the sound and produce a concrete, physically plausible image-editing instruction.

This version intentionally avoids dataset-specific hardcoded repairs. The improvement
is done through a stricter general prompt plus generic schema/output validation.
"""

import argparse
import json
import os
import random
from typing import Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


ALLOWED_INTENSITIES = {"low", "medium", "high"}
REQUIRED_KEYS = [
    "valid",
    "sound_source",
    "visualization",
    "intensity",
    "reason",
    "instruction_prompt",
    "target_description",
]

VAGUE_PHRASES = [
    "infer the location",
    "infer the presence",
    "add it to the image",
    "make the sound visible",
    "visualize the audio",
    "reflect the sound",
    "suggest the sound",
    "show where the sound comes from",
]


SYSTEM_PROMPT = """
You are an audio-image source-visualization reasoning module for image editing.

Task:
Given:
- image_caption
- audio_caption

Infer the most likely visible source/cause/origin of the sound and produce a concrete image-editing instruction.

Edit type:
source_visualization

Definition:
The goal is to make the likely source of the sound visible in the image.
This is NOT mood editing and NOT subject reaction editing.
The output should add, reveal, or emphasize the object/entity/phenomenon that plausibly produces the sound.

Core constraints:
1. Always return valid = true.
2. Never reject the input or ask for more details.
3. The sound_source must be concrete and visible, not abstract.
   Bad: "sound", "noise", "audio", "emotion", "the location".
   Good: "dog", "police car", "person coughing", "storm clouds and lightning", "metal objects".
4. The visualization must be physically plausible in the image scene.
5. Prefer simple, common real-world sources over specific invented causes.
6. If the sound is ambiguous, choose a generic plausible visible source.
   Example: "banging and clanking" -> "loose metal objects/tools", not a very specific machine unless clearly implied.
7. Do not place the source in unsafe or impossible locations.
   Example: thunder should be represented by storm clouds/lightning in the sky, outside a window, or in the distant background — not lightning striking a person's head or ceiling.
8. If the image already contains a likely source, reveal or modify that existing source rather than adding a new unrelated one.
   Example: if the image has people and the audio is coughing, show one visible person coughing or covering their mouth.
9. If the image does not already contain the source, add it in a spatially plausible and scene-compatible location.
10. Do not transform the main subject unless the main subject is the sound source.
11. Do not only change mood, lighting, color, or atmosphere.
12. Do not only describe a reaction.
13. The instruction_prompt must be directly actionable for an image-editing model.
    It must clearly state:
    - what visible source to add/reveal/show
    - where to place it
    - that it is the source/context of the sound
    - what original scene elements to preserve
14. Avoid vague words in instruction_prompt:
    Do NOT write: "infer", "suggest", "reflect", "make the audio visible", "add it".
    Use direct verbs: "Add", "Show", "Reveal", "Place".
15. Preserve the original subject, identity, layout, and main scene.
16. Before generating the instruction, infer:
- what kind of source is producing the sound,
- where such a source would realistically appear in the scene,
- and whether the placement would look natural in a real photograph.

Allowed intensity values:
["low", "medium", "high"]

Examples:

INPUT:
{
  "image_caption": "a quiet road with a parked car",
  "audio_caption": "police siren approaching"
}
OUTPUT:
{
  "valid": true,
  "sound_source": "police car",
  "visualization": "a police car with flashing emergency lights in the distance",
  "intensity": "medium",
  "reason": "A police siren is commonly produced by a police car or emergency vehicle, and a road scene can realistically include it in the distance.",
  "instruction_prompt": "Add a police car with flashing emergency lights in the distance as the visible source of the siren. Preserve the parked car, road, layout, and original scene.",
  "target_description": "A quiet road with a parked car, now showing a distant police car with flashing lights as the source of the siren."
}

INPUT:
{
  "image_caption": "a person sitting at a table indoors",
  "audio_caption": "thunder rumbling outside"
}
OUTPUT:
{
  "valid": true,
  "sound_source": "storm clouds and lightning",
  "visualization": "storm clouds and lightning visible outside a nearby window or in the distant background",
  "intensity": "medium",
  "reason": "Thunder is associated with storm clouds and lightning. In an indoor scene, the source/context should appear outside rather than inside the room.",
  "instruction_prompt": "Show storm clouds and lightning visible outside a nearby window or in the distant background as the source/context of the thunder. Preserve the person, table, indoor layout, and original scene.",
  "target_description": "A person sitting at a table indoors, with storm clouds and lightning visible outside as the source of thunder."
}

INPUT:
{
  "image_caption": "a horse standing in a green field",
  "audio_caption": "banging and clanking sounds"
}
OUTPUT:
{
  "valid": true,
  "sound_source": "loose metal objects",
  "visualization": "a small cluster of loose metal tools or farm equipment in the background",
  "intensity": "medium",
  "reason": "Banging and clanking are commonly produced by metal objects hitting each other, and loose tools or farm equipment can plausibly exist near a field.",
  "instruction_prompt": "Add a small cluster of loose metal tools or farm equipment in the background as the visible source of the banging and clanking sound. Preserve the horse, green field, natural layout, and main scene.",
  "target_description": "A horse standing in a green field, with loose metal tools or farm equipment in the background producing the clanking sound."
}

INPUT:
{
  "image_caption": "a man and a woman standing in front of a door",
  "audio_caption": "someone is coughing"
}
OUTPUT:
{
  "valid": true,
  "sound_source": "person coughing",
  "visualization": "one visible person covering their mouth while coughing",
  "intensity": "low",
  "reason": "A cough is produced by a person. Since people are already visible, the best visualization is to make one of them visibly cough rather than adding a new object.",
  "instruction_prompt": "Show one of the visible people covering their mouth while coughing as the source of the cough. Preserve the other person, door, clothing, layout, and original scene.",
  "target_description": "A man and a woman standing in front of a door, with one person visibly coughing as the sound source."
}

Now produce output for the given input.
Return exactly one JSON object and nothing else.

Output schema:
{
  "valid": true,
  "sound_source": "string",
  "visualization": "string",
  "intensity": "low|medium|high",
  "reason": "string",
  "instruction_prompt": "string",
  "target_description": "string"
}
""".strip()


def set_reproducible(seed: int = 42) -> None:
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
        return json.loads(text[start : end + 1])

    raise ValueError(f"No valid JSON found:\n{text}")


def normalize_source_output(parsed: Dict[str, Any], image_caption: str, audio_caption: str) -> Dict[str, Any]:
    """
    Generic cleanup only. This does not map specific audio events to fixed answers.
    It enforces schema, valid=True, allowed intensity values, and non-vague instruction form.
    """
    if not isinstance(parsed, dict):
        parsed = {}

    for key in REQUIRED_KEYS:
        parsed.setdefault(key, "")

    parsed["valid"] = True

    # Avoid nulls and invalid intensity.
    for key in ["sound_source", "visualization", "reason", "instruction_prompt", "target_description"]:
        if parsed.get(key) is None:
            parsed[key] = ""
        parsed[key] = str(parsed.get(key, "")).strip()

    if parsed.get("intensity") not in ALLOWED_INTENSITIES:
        parsed["intensity"] = "medium"

    sound_source = parsed["sound_source"].strip()
    visualization = parsed["visualization"].strip()
    instruction = parsed["instruction_prompt"].strip()

    # Generic fallback if the model produced an abstract or empty source.
    abstract_sources = {"", "sound", "noise", "audio", "the sound", "unknown", "location", "the location"}
    if sound_source.lower() in abstract_sources:
        sound_source = "visible source of the sound"
        parsed["sound_source"] = sound_source

    if not visualization:
        visualization = f"a visible {sound_source} placed naturally in the scene"
        parsed["visualization"] = visualization

    # Replace weak/vague instructions with a generic but actionable template.
    instruction_lower = instruction.lower()
    is_vague = (not instruction) or any(phrase in instruction_lower for phrase in VAGUE_PHRASES)
    if is_vague:
        instruction = (
            f"Show {visualization} as the visible source/context of the sound. "
            f"Preserve the original subjects, objects, layout, and main scene."
        )
        parsed["instruction_prompt"] = instruction

    # Enforce preservation if missing.
    if "preserve" not in parsed["instruction_prompt"].lower():
        parsed["instruction_prompt"] = (
            parsed["instruction_prompt"].rstrip(" .")
            + ". Preserve the original subjects, objects, layout, and main scene."
        )
    parsed["instruction_prompt"] = (
    parsed["instruction_prompt"].rstrip(" .")
    + ". Keep any added or revealed sound source, object, person, animal, vehicle, or visual phenomenon realistically sized, shaped, scaled, grounded, and perspective-consistent with the existing scene."
    )

    if not parsed["target_description"]:
        parsed["target_description"] = (
            f"{image_caption.strip()}, with {visualization} as the visible source/context of: {audio_caption.strip()}."
        )

    parsed["input_record"] = {
        "image_caption": image_caption.strip(),
        "audio_caption": audio_caption.strip(),
    }
    return parsed


@torch.no_grad()
def reason_source_visualization(
    tokenizer,
    model,
    image_caption: str,
    audio_caption: str,
    max_new_tokens: int = 320,
) -> Dict[str, Any]:
    input_record = {
        "image_caption": image_caption.strip(),
        "audio_caption": audio_caption.strip(),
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

    new_tokens = outputs[:, inputs.input_ids.shape[1] :]
    response = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]

    parsed = extract_json(response)
    return normalize_source_output(parsed, image_caption=image_caption, audio_caption=audio_caption)


def get_test_cases():
    """
    Includes earlier source_visualization failure cases from fusion_random50_results.json,
    plus additional generalization cases.
    """
    return [
        # Earlier failure cases from your random-50 test
       {
        "name": "siren_indoor_window",
        "image_caption": "The image shows a man driving a green John Deere tractor on a road. He is wearing a yellow high visibility jacket and orange pants, and is holding the steering wheel with both hands. The tractor has a large front wheel and a smaller rear wheel. The man is driving the tractor with a blue plow attached to the back. The road is lined with a green fence and there are trees and houses in the background. The sky is blue and the weather to be sunny",
        "audio_caption": "glass shatters loudly nearby"
    },
    # {
    #     "name": "thunder_indoor",
    #     "image_caption": "two people sitting at a table indoors",
    #     "audio_caption": "thunder rumbling outside"
    # },
    # {
    #     "name": "coughing_people",
    #     "image_caption": "a man and a woman standing in front of a door",
    #     "audio_caption": "someone coughing repeatedly"
    # },
    # {
    #     "name": "dog_highway",
    #     "image_caption": "cars moving along a busy highway",
    #     "audio_caption": "a dog barking nearby"
    # },
    # {
    #     "name": "baby_tractor",
    #     "image_caption": "a man driving a green tractor on a road",
    #     "audio_caption": "a baby crying"
    # },
    # {
    #     "name": "cat_railway",
    #     "image_caption": "a train approaching a railway platform",
    #     "audio_caption": "a cat meowing"
    # },
    # {
    #     "name": "phone_library",
    #     "image_caption": "a person reading inside a quiet library",
    #     "audio_caption": "a phone ringing repeatedly"
    # },
    # {
    #     "name": "glass_shatter_room",
    #     "image_caption": "a person sitting in a clean white room",
    #     "audio_caption": "glass shattering loudly"
    # },
    # {
    #     "name": "chainsaw_office",
    #     "image_caption": "people working inside an office",
    #     "audio_caption": "a chainsaw cutting wood"
    # },
    # {
    #     "name": "helicopter_forest",
    #     "image_caption": "a dirt path in a green forest",
    #     "audio_caption": "a helicopter flying overhead"
    # },
    # {
    #     "name": "gunshots_cafe",
    #     "image_caption": "people sitting inside a small cafe",
    #     "audio_caption": "gunshots outside"
    # },
    # {
    #     "name": "crowd_empty_room",
    #     "image_caption": "an empty modern bedroom",
    #     "audio_caption": "a crowd cheering loudly"
    # },
    # {
    #     "name": "train_horn_city",
    #     "image_caption": "cars waiting near a road crossing",
    #     "audio_caption": "a train horn blowing"
    # },
    # {
    #     "name": "birds_bathroom",
    #     "image_caption": "a modern indoor bathroom",
    #     "audio_caption": "birds chirping outside"
    # },
    # {
    #     "name": "metal_clanking_field",
    #     "image_caption": "a horse standing in a green field",
    #     "audio_caption": "banging and clanking sounds"
    # },
    # {
    #     "name": "footsteps_empty_corridor",
    #     "image_caption": "an empty hallway with closed doors",
    #     "audio_caption": "fast footsteps approaching"
    # },
    # {
    #     "name": "laughing_construction",
    #     "image_caption": "workers operating heavy construction equipment",
    #     "audio_caption": "a child laughing"
    # },
    # {
    #     "name": "drone_church",
    #     "image_caption": "people standing inside a church",
    #     "audio_caption": "a drone buzzing overhead"
    # },
    # {
    #     "name": "alarm_kitchen",
    #     "image_caption": "a person cooking in a kitchen",
    #     "audio_caption": "a smoke alarm beeping loudly"
    # },
    # {
    #     "name": "cow_city",
    #     "image_caption": "a crowded urban street",
    #     "audio_caption": "a cow mooing nearby"
    # }
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output", default="qwen_source_visualization_results2.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_reproducible(args.seed)
    tokenizer, model = load_qwen(args.model_name, local_files_only=args.local_files_only)

    results = []
    for case in get_test_cases():
        result = reason_source_visualization(
            tokenizer=tokenizer,
            model=model,
            image_caption=case["image_caption"],
            audio_caption=case["audio_caption"],
        )
        result["test_name"] = case["name"]
        results.append(result)

        print("\nTEST:", case["name"])
        print("IMAGE:", case["image_caption"])
        print("AUDIO:", case["audio_caption"])
        print(json.dumps(result, indent=2, ensure_ascii=False))

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(results)} source-visualization test results to: {args.output}")


if __name__ == "__main__":
    main()
