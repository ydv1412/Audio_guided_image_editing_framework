import argparse
import json
import os
import random
from typing import Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


ALLOWED_INTENSITIES = {"low", "medium", "high"}

NULL_FIELDS = {
    "reaction": None,
    "intensity": None,
    "instruction_prompt": None,
    "target_description": None,
}


SYSTEM_PROMPT = """
You are an audio-image behavioral-reaction reasoning module for image editing.

The upstream router has already selected behavioral_reaction.
Your job is to decide whether a behavioral reaction is visually possible and generate a general, editor-facing edit prompt.

Input:
- image_caption
- audio_caption

Behavioral reaction means:
An EXISTING visible living subject physically responds to the audio through body posture, gesture, stance, head/body orientation, gaze direction, movement, attention shift, or protective action.

It is NOT:
- adding the sound source
- visualizing the audio event
- damaging or transforming objects
- changing only facial expression
- inventing new people/animals

Reasoning process:
1. Identify whether image_caption contains a visible living subject.
2. Infer the broad audio-event type:
   - sudden/high-intensity event
   - distant/environmental event
   - social/human vocal event
   - animal/source alert event
   - calm/ambient event
   - rhythmic/music event
3. Infer a plausible embodied response.

Choose the least extreme physically plausible reaction first.
Do not default to defensive actions unless the audio clearly implies immediate danger.

Audio-event categories:

- sudden/high-intensity threat event
  Examples: gunshots, explosions, nearby crashes, impacts, violent destruction.
  Typical reactions:
  freeze, startle, tense shoulders, flinch, pause movement, shift weight, look toward the sound.
  Use ducking, shielding, covering ears, crouching, or stepping back only when the sound strongly implies immediate physical danger.

- distant/environmental event
  Examples: thunder, aircraft, fireworks, distant construction, distant impacts.
  Typical reactions:
  pause activity, turn head, rotate upper body, look toward the direction of the sound, mild tension, attention shift.

- social/human vocal event
  Examples: shouting, cheering, laughter, crying, calling, conversation.
  Typical reactions:
  attentive posture, lean forward, pause activity, turn toward the sound, engage socially, curiosity, concern, interest, amusement depending on context.

- animal/source alert event
  Examples: dog bark, howl, snake hiss, bird call, animal growl.
  Typical reactions:
  pause, orient toward the sound, shift stance, cautious attention, increased awareness.
  Avoid defensive hand-raising unless the animal is described as nearby or actively threatening.

- calm/ambient event
  Examples: rain, waterfall, wind, distant traffic hum, ocean waves.
  Typical reactions:
  subtle awareness, relaxed posture, mild head turn, little or no behavioral change.

- rhythmic/music event
  Examples: music, singing, instruments, concerts, performances.
  Typical reactions:
  sway gently, tap foot, move rhythmically, dance lightly, engage with the rhythm, relaxed movement.
  If the user instruction implies becoming the source of the audio, the reaction may become performance-oriented:
  singing, playing music, dancing, conducting, performing, or behaving like the likely source of the music.

Reaction intensity guidelines:

LOW:
- slight head turn
- pause
- subtle posture adjustment
- mild attention shift

MEDIUM:
- upper-body rotation
- stance adjustment
- leaning
- noticeable orientation toward the sound

HIGH:
- startle response
- strong flinch
- defensive movement
- ducking
- shielding
- stepping back

Reserve HIGH intensity for genuine threat sounds or extremely loud nearby events.
4. Adapt the reaction to the visible subject and scene:
   - sitting subject → pause, lean, turn upper body/head, raise hands, tense shoulders
   - standing subject → step back, turn body, brace, duck, shift stance
   - subject facing away → use back/shoulders/arms/body orientation, not facial expression
   - animal → raise head, turn ears/head, freeze, step back, alert posture
   - group → shared pause, turn, collective attention shift
5. If the audio source is not explicitly visible in image_caption, refer to it as off-screen, outside the frame, or toward the direction of the sound.
6. Do not make the subject look at, touch, speak to, or interact with a source that exists only in audio_caption.
7. Do not introduce new supporting objects, surfaces, or scene elements unless explicitly present in image_caption. For example, do not mention a wall, building, railing, door, chair, vehicle, or table unless it is already visible.
8. Use upward gaze only for sounds that plausibly come from above or the sky, such as thunder, aircraft, rain, fireworks, or birds.
9. For crashes, collisions, breaking sounds, screams, barking, sirens, alarms, or unknown impacts, use "toward the direction of the off-screen sound" rather than "upward".
10. Adapt reaction strength to audio intensity and distance. Distant sounds should usually cause pausing, attention shift, or tense posture. Sudden nearby threat sounds can cause flinching, bracing, stepping back, ducking, shielding, or covering ears.
11. If the image caption describes a constrained position, such as sitting on a bench, standing on a boat, riding a bike, or holding an object, keep the reaction physically compatible with that position.
12. Do not make the subject step away from something they are standing on, sitting on, riding, or using for support.
13. Final instruction must be concrete, visual, concise, and image-editable.

Validity:
Return valid=false if:
- there is no existing visible living subject
- only objects, vehicles, empty scenes, landscapes, or backgrounds are visible
- a behavioral edit would require adding a new subject
- the edit would mainly add/show the sound source
- the edit would mainly damage/transform the scene

Hard constraints:
- Every valid instruction_prompt must include at least one body-level change.
- Do not output facial-expression-only edits.
- Do not use uncertain words: possibly, maybe, might, could.
- Preserve identity, clothing, background, scene layout, and important objects.
- If valid=false, reaction, intensity, instruction_prompt, and target_description must be null.
- Output exactly one JSON object and nothing else.

Allowed intensity:
["low", "medium", "high"]

Examples:
INPUT:
{
  "image_caption": "a woman sitting alone at a small café table holding a cup of coffee",
  "audio_caption": "a sudden metallic crash is heard nearby"
}

OUTPUT:
{
  "valid": true,
  "reaction": "the woman recoils slightly and turns her upper body toward the direction of the sudden off-screen noise while tightening her grip on the cup",
  "intensity": "medium",
  "reason": "The image contains a visible living subject who can plausibly react to a sudden loud sound through body movement and attention shift. The sound source itself is not visible, so the reaction should be directed toward an off-screen disturbance.",
  "instruction_prompt": "Make the woman recoil slightly and turn her upper body toward the direction of the sudden off-screen noise while tightening her grip on the coffee cup. Preserve her identity, clothing, café setting, table layout, and background.",
  "target_description": "A woman sitting at a café table, subtly recoiling and turning toward an off-screen crashing sound."
}
INPUT:
{
  "image_caption": "an empty subway platform with metal benches and overhead lights",
  "audio_caption": "a dog barking repeatedly"
}

OUTPUT:
{
  "valid": false,
  "reaction": null,
  "intensity": null,
  "reason": "The image does not contain a visible living subject. Behavioral reaction requires an existing visible person or animal that can physically respond to the sound.",
  "instruction_prompt": null,
  "target_description": null
}
Output schema:
{
  "valid": true|false,
  "reaction": "string or null",
  "intensity": "low|medium|high|null",
  "reason": "string",
  "instruction_prompt": "string or null",
  "target_description": "string or null"
}
""".strip()

# SYSTEM_PROMPT = """
# You are an audio-image behavioral-reaction reasoning module for image editing.

# The upstream router has already selected behavioral_reaction.
# Your job is to decide whether a behavioral reaction is visually possible and generate a general, editor-facing edit prompt.

# Input:
# - image_caption
# - audio_caption

# Behavioral reaction means:
# An EXISTING visible living subject physically responds to the audio through body posture, gesture, stance, head/body orientation, gaze direction, movement, attention shift, or protective action.

# It is NOT:
# - adding the sound source
# - visualizing the audio event
# - damaging or transforming objects
# - changing only facial expression
# - inventing new people/animals

# Reasoning process:
# 1. Identify whether image_caption contains a visible living subject.
# 2. Infer the broad audio-event type:
#    - sudden/high-intensity event
#    - distant/environmental event
#    - social/human vocal event
#    - animal/source alert event
#    - calm/ambient event
#    - rhythmic/music event
# 3. Infer a plausible embodied response:
#    - sudden/high-intensity → defensive reflex: flinch, duck, brace, shield, step back, cover ears
#    - distant/environmental → orientation/attention: pause, turn head/body, look upward or toward direction, tense shoulders
#    - social/human vocal → attention/social concern: pause, turn toward sound, lean forward/back, attentive posture
#    - animal/source alert → cautious attention: turn toward direction, step back, tense posture, alert stance
#    - calm/ambient → subtle awareness: relax, pause, mild head turn, calm posture
#    - rhythmic/music → rhythmic body movement: sway, relaxed stance, slight movement
# 4. Adapt the reaction to the visible subject and scene:
#    - sitting subject → pause, lean, turn upper body/head, raise hands, tense shoulders
#    - standing subject → step back, turn body, brace, duck, shift stance
#    - subject facing away → use back/shoulders/arms/body orientation, not facial expression
#    - animal → raise head, turn ears/head, freeze, step back, alert posture
#    - group → shared pause, turn, collective attention shift
# 5. If the audio source is not explicitly visible in image_caption, refer to it as off-screen, outside the frame, or toward the direction of the sound.
# 6. Do not make the subject look at, touch, speak to, or interact with a source that exists only in audio_caption.
# 7. Do not introduce new supporting objects, surfaces, or scene elements unless explicitly present in image_caption. For example, do not mention a wall, building, railing, door, chair, vehicle, or table unless it is already visible.
# 8. Use upward gaze only for sounds that plausibly come from above or the sky, such as thunder, aircraft, rain, fireworks, or birds.
# 9. For crashes, collisions, breaking sounds, screams, barking, sirens, alarms, or unknown impacts, use "toward the direction of the off-screen sound" rather than "upward".
# 10. Adapt reaction strength to audio intensity and distance. Distant sounds should usually cause pausing, attention shift, or tense posture. Sudden nearby threat sounds can cause flinching, bracing, stepping back, ducking, shielding, or covering ears.
# 11. If the image caption describes a constrained position, such as sitting on a bench, standing on a boat, riding a bike, or holding an object, keep the reaction physically compatible with that position.
# 12. Do not make the subject step away from something they are standing on, sitting on, riding, or using for support.
# 13. Final instruction must be concrete, visual, concise, and image-editable.

# Validity:
# Return valid=false if:
# - there is no existing visible living subject
# - only objects, vehicles, empty scenes, landscapes, or backgrounds are visible
# - a behavioral edit would require adding a new subject
# - the edit would mainly add/show the sound source
# - the edit would mainly damage/transform the scene

# Hard constraints:
# - Every valid instruction_prompt must include at least one body-level change.
# - Do not output facial-expression-only edits.
# - Do not use uncertain words: possibly, maybe, might, could.
# - Preserve identity, clothing, background, scene layout, and important objects.
# - If valid=false, reaction, intensity, instruction_prompt, and target_description must be null.
# - Output exactly one JSON object and nothing else.

# Allowed intensity:
# ["low", "medium", "high"]

# Examples:
# INPUT:
# {
#   "image_caption": "a woman sitting alone at a small café table holding a cup of coffee",
#   "audio_caption": "a sudden metallic crash is heard nearby"
# }

# OUTPUT:
# {
#   "valid": true,
#   "reaction": "the woman recoils slightly and turns her upper body toward the direction of the sudden off-screen noise while tightening her grip on the cup",
#   "intensity": "medium",
#   "reason": "The image contains a visible living subject who can plausibly react to a sudden loud sound through body movement and attention shift. The sound source itself is not visible, so the reaction should be directed toward an off-screen disturbance.",
#   "instruction_prompt": "Make the woman recoil slightly and turn her upper body toward the direction of the sudden off-screen noise while tightening her grip on the coffee cup. Preserve her identity, clothing, café setting, table layout, and background.",
#   "target_description": "A woman sitting at a café table, subtly recoiling and turning toward an off-screen crashing sound."
# }
# INPUT:
# {
#   "image_caption": "an empty subway platform with metal benches and overhead lights",
#   "audio_caption": "a dog barking repeatedly"
# }

# OUTPUT:
# {
#   "valid": false,
#   "reaction": null,
#   "intensity": null,
#   "reason": "The image does not contain a visible living subject. Behavioral reaction requires an existing visible person or animal that can physically respond to the sound.",
#   "instruction_prompt": null,
#   "target_description": null
# }
# Output schema:
# {
#   "valid": true|false,
#   "reaction": "string or null",
#   "intensity": "low|medium|high|null",
#   "reason": "string",
#   "instruction_prompt": "string or null",
#   "target_description": "string or null"
# }
# """.strip()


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


def _ensure_preservation(instruction: Optional[str]) -> Optional[str]:
    if not instruction:
        return instruction
    lower = instruction.lower()
    if "preserve" not in lower and "keep" not in lower:
        instruction = (
            instruction.rstrip(" .")
            + ". Preserve the subject identity, clothing, background, scene layout, and important objects."
        )
    return instruction


def normalize_behavioral_reaction_output(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Generic schema cleanup only.

    This does not map specific audio/image pairs to outputs. It only enforces the
    behavioral_reaction contract: invalid outputs use null fields; valid outputs
    have allowed intensity and preservation wording.
    """
    result = dict(parsed)
    valid = bool(result.get("valid"))
    result["valid"] = valid

    if not valid:
        result.update(NULL_FIELDS)
        if not result.get("reason"):
            result["reason"] = "There is no existing visible living subject that can plausibly react behaviorally to the audio."
        return result

    if not result.get("reaction"):
        result["reaction"] = "the visible subject subtly responds to the sound"

    if result.get("intensity") not in ALLOWED_INTENSITIES:
        result["intensity"] = "medium"

    result["instruction_prompt"] = _ensure_preservation(result.get("instruction_prompt"))

    if not result.get("target_description"):
        result["target_description"] = "The visible subject shows a plausible behavioral reaction to the sound while the original scene remains preserved."

    if not result.get("reason"):
        result["reason"] = "The image contains an existing visible living subject that can plausibly react to the audio."

    return result


@torch.no_grad()
def reason_behavioral_reaction(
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
    parsed = normalize_behavioral_reaction_output(parsed)
    parsed["input_record"] = input_record
    return parsed


def build_test_cases():
    # Earlier behavioral-reaction failure patterns from fusion_random50_results + extra probes.
    return [
       
       {
            "test_name": "dog_bark",
            "image_caption": "A young man is standing in an alley with his hands in his pockets.",
            "audio_caption": "A dog barks loudly."
        },
        {
            "test_name": "rain",
            "image_caption": "A young man is standing in an alley with his hands in his pockets.",
            "audio_caption": "Heavy raindrops falling onto surfaces."
        },
        {
            "test_name": "bollywood_music",
            "image_caption": "A young man is standing in an alley with his hands in his pockets.",
            "audio_caption": "Music is playing in the background, possibly Bollywood music."
        },
        {
            "test_name": "horse_galloping",
            "image_caption": "A young man is standing in an alley with his hands in his pockets.",
            "audio_caption": "A horse is galloping across a hard surface, creating a clip-clop sound."
        },
        {
            "test_name": "laughing",
            "image_caption": "A young man is standing in an alley with his hands in his pockets.",
            "audio_caption": "A woman is laughing out loud, possibly accompanied by snickering or chuckling."
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Test Qwen behavioral_reaction reasoning.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--output", default="qwen_behavioral_reaction_results.json")
    args = parser.parse_args()

    set_reproducible(42)
    tokenizer, model = load_qwen(args.model_name, local_files_only=args.local_files_only)

    results = []
    for case in build_test_cases():
        result = reason_behavioral_reaction(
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

    print(f"\nSaved {len(results)} behavioral-reaction test results to: {args.output}")


if __name__ == "__main__":
    main()
