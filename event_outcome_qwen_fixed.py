import argparse
import json
import os
import random
from typing import Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


ALLOWED_INTENSITIES = {"low", "medium", "high"}

NULL_FIELDS = {
    "event_outcome": None,
    "intensity": None,
    "instruction_prompt": None,
    "target_description": None,
}


SYSTEM_PROMPT = """
You are an audio-image event-outcome reasoning module for image editing.

Task:
Given:
- image_caption
- audio_caption

Decide whether an EXISTING visible subject/object in the image can physically undergo the audio event.
If yes, describe the resulting physical visual outcome.
If no, return valid=false.

Edit type:
event_outcome

Definition:
Event outcome means the existing image subject/object is directly affected by the audio event and undergoes a visible physical state change.
This is stricter than behavioral_reaction and event_addition.

Event outcome is VALID only when:
- the image already contains a subject/object that can be physically affected, AND
- the audio describes or strongly implies a physical event/action that can happen to that subject/object, AND
- the result is a visible physical change to the existing subject/object.

Valid physical outcomes include:
- breaking, shattering, cracking
- falling, slipping, collapsing
- impact, crash, collision, explosion damage
- door/window/object slamming or shaking
- liquid spilling or object being knocked over
- subject/object becoming wet, burned, damaged, displaced, or physically altered

Event outcome is INVALID when the audio only describes:
- a sound source to reveal: dog barking, phone ringing, siren, crowd cheering, baby crying
- a mood or atmosphere: music, laughter, crying, shouting, wind ambience
- an emotional/behavioral reaction: looking, turning, smiling, worrying, becoming alert
- a new object/event that should be added instead of affecting an existing object

Critical invalid rule:
Ordinary sounds such as cheering, clapping, speaking, crying, laughing, barking, mooing, sirens, traffic, wind, rain, music, phone ringing, animal sounds, or roaring do NOT physically damage or transform objects.
Do NOT claim that loud sound pressure breaks glass, moves objects, damages objects, or changes a subject unless the audio explicitly describes physical impact, breaking, explosion, crash, fall, slam, collision, shatter, spill, burn, or object motion.

Important distinction:
- source_visualization: add/show what makes the sound.
- behavioral_reaction: make a person/animal react to sound.
- event_addition: add new sound-related content.
- event_outcome: physically change an existing visible subject/object because it undergoes the event.

Hard rules:
1. Use both image_caption and audio_caption.
2. Do not invent a new main subject to undergo the event.
3. Do not convert emotional reaction into physical outcome.
4. Do not output looking, turning, noticing, reacting, smiling, worrying, or being scared as event_outcome.
5. If the existing image subject/object cannot plausibly undergo the audio event, output valid=false.
6. If valid=false, event_outcome, intensity, instruction_prompt, and target_description MUST be null.
7. If valid=true, instruction_prompt must be concrete, visual, and image-editable.
8. If valid=true, preserve the original subject identity, scene layout, and important objects.
9. Output exactly one JSON object and nothing else.

Allowed intensity values:
["low", "medium", "high"]

Examples:

INPUT:
{
  "image_caption": "a glass of water on a table",
  "audio_caption": "glass breaking loudly"
}
OUTPUT:
{
  "valid": true,
  "event_outcome": "the glass is broken with shards on the table",
  "intensity": "high",
  "reason": "The image contains a glass, and the audio describes glass breaking, so the existing glass can physically undergo the event.",
  "instruction_prompt": "Show the existing glass broken into visible shards on the table as the outcome of the loud breaking sound. Preserve the table, surrounding objects, and scene layout.",
  "target_description": "A table with the original glass now broken into shards after the glass-breaking event."
}

INPUT:
{
  "image_caption": "a glass of water on a table",
  "audio_caption": "glass breaking loudly"
}
OUTPUT:
{
  "valid": true,
  "event_outcome": "the glass is broken with shards on the table",
  "intensity": "high",
  "reason": "The image contains a glass, and the audio describes glass breaking, so the existing glass can physically undergo the event.",
  "instruction_prompt": "Show the existing glass broken into visible shards on the table as the outcome of the loud breaking sound. Preserve the table, surrounding objects, and scene layout.",
  "target_description": "A table with the original glass now broken into shards after the glass-breaking event."
}

INPUT:
{
  "image_caption": "a person standing in a street",
  "audio_caption": "gunshots being fired"
}
OUTPUT:
{
  "valid": true,
  "event_outcome": "the person appears struck by gunfire with a non-graphic visible impact on their clothing",
  "intensity": "high",
  "reason": "The image contains a visible person, and gunshots imply a projectile impact event that can physically affect the subject. The outcome is represented conservatively without graphic injury.",
  "instruction_prompt": "Show the visible person as if struck by gunfire, with a non-graphic visible impact on their clothing and a slight recoiling posture. Avoid blood or gore. Preserve the street setting, background, and scene layout.",
  "target_description": "A person standing in a street, shown with a non-graphic gunfire impact on their clothing while the street scene remains preserved."
}

INPUT:
{
  "image_caption": "a small blue car parked on the side of a road",
  "audio_caption": "someone is making a popping sound with their mouth"
}
OUTPUT:
{
  "valid": false,
  "event_outcome": null,
  "intensity": null,
  "reason": "The mouth-popping sound is produced by a person, but the image contains a parked car. The sound does not physically affect the car or change its state.",
  "instruction_prompt": null,
  "target_description": null
}

INPUT:
{
  "image_caption": "a wooden door in a room",
  "audio_caption": "a door slams suddenly"
}
OUTPUT:
{
  "valid": true,
  "event_outcome": "the wooden door is slammed shut and visibly shaking",
  "intensity": "medium",
  "reason": "The image contains a door, and the audio describes a door slamming, so the existing door can physically undergo the event.",
  "instruction_prompt": "Show the existing wooden door forcefully slammed shut with slight motion blur or vibration lines. Preserve the room layout and surrounding objects.",
  "target_description": "A wooden door in a room, now shown slammed shut and slightly shaking."
}

INPUT:
{
  "image_caption": "a woman on roller skates talking on a cell phone",
  "audio_caption": "a loud roar"
}
OUTPUT:
{
  "valid": false,
  "event_outcome": null,
  "intensity": null,
  "reason": "A roar is an external sound source and does not directly physically transform or damage the woman. This would be behavioral reaction or source visualization, not event_outcome.",
  "instruction_prompt": null,
  "target_description": null
}

Output schema:
{
  "valid": true|false,
  "event_outcome": "string or null",
  "intensity": "low|medium|high|null",
  "reason": "string",
  "instruction_prompt": "string or null",
  "target_description": "string or null"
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


def _audio_has_physical_event(audio_caption: str) -> bool:
    audio = (audio_caption or "").lower()

    physical_event_terms = [
        "break", "breaking", "broken",
        "shatter", "shattering", "shattered",
        "crack", "cracking", "cracked",
        "fall", "falling", "fell",
        "drop", "dropped", "dropping",
        "collapse", "collapsing", "collapsed",
        "crash", "crashing", "crashed",
        "collision", "collide", "colliding",
        "impact", "hit", "hitting",
        "knock", "knocking", "knocked",
        "explode", "explosion", "exploding", "exploded", "blast",
        "slam", "slamming", "slammed",
        "spill", "spilling", "spilled",
        "tear", "tearing", "torn",
        "burn", "burning", "burned",
        "burst", "bursting",
        "banging", "clanking",
        "object is falling", "objects fall",
        "liquid spills",
        "water spills",
    ]

    return any(term in audio for term in physical_event_terms)


def _audio_is_ordinary_external_sound(audio_caption: str) -> bool:
    audio = (audio_caption or "").lower()

    ordinary_terms = [
        "cheer", "cheering",
        "clap", "clapping",
        "speak", "speaking", "speech", "talking",
        "cry", "crying", "baby crying",
        "laugh", "laughing",
        "bark", "barking",
        "moo", "mooing",
        "siren",
        "traffic", "horn", "honking",
        "wind",
        "rain",
        "music", "singing",
        "phone", "ringing",
        "roar",
        "meow", "meowing",
        "chirp", "chirping",
        "crowd",
    ]

    return any(term in audio for term in ordinary_terms)


def _contains_reaction_only_language(text: str) -> bool:
    text = (text or "").lower()

    reaction_terms = [
        "look", "looks", "looking",
        "turn", "turns", "turning",
        "notice", "noticing",
        "react", "reacting",
        "concern", "worried",
        "scared", "afraid", "alert",
        "smile", "smiling",
        "curious", "interest",
        "gaze", "stare", "staring",
    ]

    physical_terms = [
        "break", "broken", "shatter", "crack",
        "fall", "falling", "collapse",
        "damage", "damaged",
        "explode", "burn", "wet",
        "spill", "spilled",
        "slam", "slammed",
        "shake", "shaking",
        "knock", "knocked",
        "hit", "impact",
        "tear", "torn",
        "bend", "bent",
        "displace", "displaced",
        "overturn", "overturned",
    ]

    return any(t in text for t in reaction_terms) and not any(t in text for t in physical_terms)


def _ensure_preservation(instruction: Optional[str]) -> Optional[str]:
    if not instruction:
        return instruction

    lower = instruction.lower()

    if "preserve" not in lower and "keep" not in lower:
        instruction = (
            instruction.rstrip(" .")
            + ". Preserve the original subject/object, scene layout, and important background elements."
        )

    return instruction


def normalize_event_outcome_output(
    parsed: Dict[str, Any],
    image_caption: str,
    audio_caption: str,
) -> Dict[str, Any]:
    """
    Generic schema repair and safety cleanup.

    This avoids dataset-specific mappings.
    It enforces the event_outcome contract:
    - valid=true only when there is a physical event.
    - ordinary external sounds do not cause physical outcome.
    - invalid outputs must use null fields.
    """
    result = dict(parsed)

    valid = bool(result.get("valid"))
    outcome = result.get("event_outcome")
    instruction = result.get("instruction_prompt")
    target = result.get("target_description")

    audio_has_physical_event = _audio_has_physical_event(audio_caption)
    audio_is_ordinary_external = _audio_is_ordinary_external_sound(audio_caption)

    combined = " ".join(str(x or "") for x in [outcome, instruction, target])

    # Guard 1:
    # Ordinary sounds cannot physically transform objects unless physical event is explicit.
    if valid and audio_is_ordinary_external and not audio_has_physical_event:
        valid = False
        result["reason"] = (
            "The audio describes an ordinary external sound, not a physical event that directly "
            "changes the existing subject/object. Loudness alone is not enough for event_outcome."
        )

    # Guard 2:
    # If there is no physical-event cue at all, event_outcome should usually be invalid.
    if valid and not audio_has_physical_event:
        valid = False
        result["reason"] = (
            "The audio does not explicitly describe a physical event such as breaking, falling, "
            "crashing, exploding, slamming, spilling, burning, or collision. Therefore the existing "
            "image subject/object should not be physically changed."
        )

    # Guard 3:
    # Reject behavioral/emotional outputs.
    if valid and _contains_reaction_only_language(combined):
        valid = False
        result["reason"] = (
            "The proposed output describes a behavioral or emotional reaction rather than "
            "a physical state change to an existing subject/object, so it is not event_outcome."
        )

    result["valid"] = valid

    if not valid:
        result.update(NULL_FIELDS)

        if not result.get("reason"):
            result["reason"] = (
                "The existing image subject/object does not plausibly undergo a direct physical "
                "state change from the audio event."
            )

        return result

    if not result.get("event_outcome"):
        result["event_outcome"] = (
            "the existing subject/object undergoes a visible physical change from the audio event"
        )

    if result.get("intensity") not in ALLOWED_INTENSITIES:
        result["intensity"] = "medium"

    result["instruction_prompt"] = _ensure_preservation(result.get("instruction_prompt"))

    if not result.get("target_description"):
        result["target_description"] = (
            f"{image_caption}, after the visible physical outcome caused by {audio_caption}."
        )

    if not result.get("reason"):
        result["reason"] = (
            "The existing image subject/object can plausibly undergo the physical event described by the audio."
        )

    return result


@torch.no_grad()
def reason_event_outcome(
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
        {
            "role": "user",
            "content": json.dumps(input_record, indent=2, ensure_ascii=False),
        },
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
    parsed = normalize_event_outcome_output(parsed, image_caption, audio_caption)
    parsed["input_record"] = input_record

    return parsed


def build_test_cases():
    return [
            {
        "test_name": "siren_indoor_window",
        "image_caption": "The image shows a man driving a green John Deere tractor on a road. He is wearing a yellow high visibility jacket and orange pants, and is holding the steering wheel with both hands. The tractor has a large front wheel and a smaller rear wheel. The man is driving the tractor with a blue plow attached to the back. The road is lined with a green fence and there are trees and houses in the background. The sky is blue and the weather to be sunny",
        "audio_caption": "glass shatters loudly nearby"
    },
        # {
        #     "test_name": "boat_thunder",
        # "image_caption": "A person is standing on an old wooden boat at night with their back to the camera.",
        # "audio_caption": "breaking and falling sound"
        # },
        
        #     {
        # "test_name": "person_blast",
        # "image_caption": "A person is standing in a street.",
        # "audio_caption": "gunshots being fired"
        # },
        # {
        #     "test_name": "earlier_fail_clanking_forest_invalid",
        #     "image_caption": "A dirt path in the middle of a lush green forest",
        #     "audio_caption": "banging and clanking",
        # },
        # {
        #     "test_name": "earlier_fail_blender_car_invalid",
        #     "image_caption": "A small blue car parked on the side of a road",
        #     "audio_caption": "a blender or food processor is being used",
        # },
        # {
        #     "test_name": "earlier_fail_laughter_woman_invalid",
        #     "image_caption": "A woman on roller skates talking on a cell phone",
        #     "audio_caption": "someone is laughing like a witch",
        # },
        # {
        #     "test_name": "earlier_fail_baby_horse_invalid",
        #     "image_caption": "A brown horse standing on top of a lush green field",
        #     "audio_caption": "a baby is crying",
        # },
        # {
        #     "test_name": "earlier_fail_roar_woman_invalid",
        #     "image_caption": "A woman on roller skates talking on a cell phone",
        #     "audio_caption": "a loud roar",
        # },
        # {
        #     "test_name": "valid_car_explosion",
        #     "image_caption": "a parked car on the side of the road",
        #     "audio_caption": "a car engine starts and then explodes",
        # },
        # {
        #     "test_name": "valid_glass_breaking",
        #     "image_caption": "a glass of water on a table",
        #     "audio_caption": "glass breaking loudly",
        # },
        # {
        #     "test_name": "valid_door_slam",
        #     "image_caption": "a wooden door in a room",
        #     "audio_caption": "a door slams suddenly",
        # },
        # {
        #     "test_name": "valid_window_shatter",
        #     "image_caption": "a closed window in a room",
        #     "audio_caption": "glass shatters loudly",
        # },
        # {
        #     "test_name": "valid_water_spill",
        #     "image_caption": "a cup of water on a desk",
        #     "audio_caption": "liquid spills onto a hard surface",
        # },
        # {
        #     "test_name": "valid_book_fall",
        #     "image_caption": "a stack of books on a shelf",
        #     "audio_caption": "several objects fall and hit the floor",
        # },
        {
            "test_name": "invalid_siren_person",
            "image_caption": "a person standing in a street",
            "audio_caption": "an emergency siren is approaching",
        },
        {
            "test_name": "invalid_music_stairs",
            "image_caption": "a man standing near the staircase on the top",
            "audio_caption": "multiple bang and fall",
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Test Qwen event_outcome reasoning.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--output", default="qwen_event_outcome_results.json")
    args = parser.parse_args()

    set_reproducible(42)

    tokenizer, model = load_qwen(
        model_name=args.model_name,
        local_files_only=args.local_files_only,
    )

    results = []

    for case in build_test_cases():
        result = reason_event_outcome(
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

    print(f"\nSaved {len(results)} event-outcome test results to: {args.output}")


if __name__ == "__main__":
    main()