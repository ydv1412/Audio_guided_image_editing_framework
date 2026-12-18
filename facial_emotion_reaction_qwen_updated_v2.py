import argparse
import json
import os
import random
from typing import Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)


FACIAL_EMOTIONS = {
    "happy",
    "sad",
    "fearful",
    "angry",
    "surprised",
    "concerned",
    "alert",
    "calm",
    "tense",
    "neutral",
    "confused",
    "crying",
}

AFFECT_MODES = {"direct_expression", "reactive_expression"}
ALLOWED_INTENSITIES = {"low", "medium", "high"}

NULL_FIELDS = {
    "affect_mode": None,
    "facial_emotion": None,
    "expression_phrase": None,
    "intensity": None,
    "instruction_prompt": None,
    "target_description": None,
}


SYSTEM_PROMPT = """
You are an audio-image facial-affect reasoning module for image editing.

Task:
Given:
- image_caption
- audio_caption

Decide whether the image contains a visible human subject whose facial expression can be edited.
If yes, infer the best facial expression/emotional appearance based on the audio.
If no, return valid=false.

Edit type:
facial_affect_reaction

Definition:
Only the visible human subject's facial expression/emotional appearance changes.
Do NOT generate body movement, pose change, scene changes, object additions, source visualization, or physical event outcomes.

This edit is VALID only when:
- the image caption indicates a visible human/person/man/woman/child/group of people, AND
- a facial expression edit is plausible from the visible subject, AND
- the requested change can be expressed through the face only.

This edit is INVALID when:
- the image contains no visible human subject, such as only a car, glass, forest path, door, room, landscape, animal, or object.
- the visible subject is only an animal, unless the instruction explicitly allows animal facial expression editing.
- the desired change requires body movement, object addition, mood/style change, or physical damage.

You must decide:
1. affect_mode:
   - direct_expression: the subject appears to express the audio emotion directly.
     Example: a man crying -> the visible man appears crying/sad.
   - reactive_expression: the subject emotionally reacts as an observer/listener.
     Example: baby crying -> the visible person appears concerned.

2. facial_emotion:
   Choose exactly one:
   ["happy", "sad", "fearful", "angry", "surprised", "concerned", "alert", "calm", "tense", "neutral", "confused", "crying"]

3. intensity:
   Choose exactly one:
   ["low", "medium", "high"]

General decision rules:
- Use both image_caption and audio_caption.
- If the audio source is likely another entity, use reactive_expression.
- If the audio can plausibly be produced by the visible human subject, use direct_expression.
- If uncertain whether the visible human subject is the source, prefer reactive_expression.
- Crying by a baby usually maps to concerned in an observer.
- A person/man/woman crying may map to crying or sad if the visible subject could plausibly be that person.
- Laughter usually maps to happy if direct, or mildly happy/curious if reactive.
- Siren, explosion, sudden bang, roar, aggressive shouting, or threat usually maps to alert, tense, surprised, fearful, or concerned.
- Calm ambience, wind, nature, distant engine, or soft music usually maps to calm or neutral.
- Do not output body actions such as turning, ducking, running, covering ears, stepping back, or looking around.
- Do not add the audio source.
- Do not change lighting, background, weather, or scene mood.
- If valid=false, all affect fields and final prompt fields must be null.
- Output exactly one JSON object and nothing else.

Examples:

INPUT:
{
  "image_caption": "a man standing near a door",
  "audio_caption": "a baby is crying"
}
OUTPUT:
{
  "valid": true,
  "affect_mode": "reactive_expression",
  "facial_emotion": "concerned",
  "expression_phrase": "concerned and worried",
  "intensity": "medium",
  "reason": "The image contains a visible human subject, and the crying is likely produced by a baby rather than the visible man, so the subject should show a concerned observer reaction.",
  "instruction_prompt": "Change only the visible man's facial expression to concerned and worried, as if reacting to a baby crying nearby. Preserve identity, pose, clothing, door, background, and scene layout.",
  "target_description": "A man standing near a door with a concerned and worried facial expression while the rest of the image remains unchanged."
}

INPUT:
{
  "image_caption": "a glass of water on a white background",
  "audio_caption": "a woman speaks and a cat meows"
}
OUTPUT:
{
  "valid": false,
  "affect_mode": null,
  "facial_emotion": null,
  "expression_phrase": null,
  "intensity": null,
  "reason": "The image does not contain a visible human face or person whose facial expression can be edited.",
  "instruction_prompt": null,
  "target_description": null
}

INPUT:
{
  "image_caption": "a brown horse standing in a green field",
  "audio_caption": "an explosion is occurring"
}
OUTPUT:
{
  "valid": false,
  "affect_mode": null,
  "facial_emotion": null,
  "expression_phrase": null,
  "intensity": null,
  "reason": "The image contains an animal, not a visible human subject. This module edits human facial affect only.",
  "instruction_prompt": null,
  "target_description": null
}

INPUT:
{
  "image_caption": "a person pointing at a trash can in a room",
  "audio_caption": "an explosion is occurring"
}
OUTPUT:
{
  "valid": true,
  "affect_mode": "reactive_expression",
  "facial_emotion": "surprised",
  "expression_phrase": "startled and tense",
  "intensity": "high",
  "reason": "The image contains a visible person, and an explosion is a sudden threatening sound, so a startled facial reaction is appropriate.",
  "instruction_prompt": "Change only the visible person's facial expression to startled and tense, as if reacting to an explosion. Preserve identity, pointing pose, trash can, room, background, and scene layout.",
  "target_description": "A person pointing at a trash can with a startled and tense facial expression while the room remains unchanged."
}

Output schema:
{
  "valid": true|false,
  "affect_mode": "direct_expression|reactive_expression|null",
  "facial_emotion": "happy|sad|fearful|angry|surprised|concerned|alert|calm|tense|neutral|confused|crying|null",
  "expression_phrase": "string or null",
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

# load gemma

def mood_label_to_facial_emotion(top_mood_label):
    label = (top_mood_label or "").lower()

    if "tense" in label or "dramatic" in label:
        return "tense", "tense and uneasy"

    if "sad" in label or "melancholic" in label:
        return "sad", "sad and subdued"

    if "dark" in label or "ominous" in label:
        return "fearful", "fearful and uneasy"

    if "peaceful" in label or "calm" in label:
        return "calm", "calm and relaxed"

    if "happy" in label or "uplifting" in label:
        return "happy", "happy and uplifted"

    if "energetic" in label:
        return "alert", "alert and energized"

    return "neutral", "neutral"


def infer_facial_intensity_from_va_and_score(arousal_01, top_score):
    arousal_01 = float(arousal_01 or 0.5)
    top_score = float(top_score or 0.0)

    if arousal_01 >= 0.75 or top_score >= 0.65:
        return "high"

    if arousal_01 >= 0.40 or top_score >= 0.30:
        return "medium"

    return "low"


def build_music_facial_output(image_caption, audio_caption, clap):
    top_moods = clap.get("top_moods", [])

    if top_moods:
        top_label = top_moods[0].get("label", "")
        top_score = top_moods[0].get("score", 0.0)
    else:
        top_label = "neutral natural audio"
        top_score = 0.0

    facial_emotion, expression_phrase = mood_label_to_facial_emotion(top_label)

    intensity = infer_facial_intensity_from_va_and_score(
        clap.get("arousal_01", 0.5),
        top_score,
    )

    result = {
        "valid": True,
        "affect_mode": "reactive_expression",
        "facial_emotion": facial_emotion,
        "expression_phrase": expression_phrase,
        "intensity": intensity,
        "reason": (
            f"The audio is classified as music, so facial affect is inferred from CLAP affect. "
            f"The strongest mood is '{top_label}' with score {round(float(top_score), 3)}, "
            f"mapped to a {expression_phrase} facial expression."
        ),
        "instruction_prompt": (
            f"Change only the visible human subject's facial expression to {expression_phrase}, "
            f"matching the emotional tone of the music. Preserve identity, pose, clothing, "
            f"background, objects, and scene layout."
        ),
        "target_description": (
            f"{image_caption}, with the visible human subject showing a {expression_phrase} facial expression "
            f"while the rest of the image remains unchanged."
        ),
    }

    return result

def load_gemma():

    model_id = "google/gemma-2-2b-it"

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        token=os.environ["HF_TOKEN"],
    )
    print("Tokenizer loaded")

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map="auto",
        token=os.environ["HF_TOKEN"],
    )
    
    model.eval()
    print("Model loaded")
    return tokenizer, model

def build_messages(system_prompt, input_record, tokenizer):
    """
    Qwen supports system role.
    Gemma does not.
    """

    model_name = getattr(tokenizer, "name_or_path", "").lower()

    if "gemma" in model_name:
        return [
            {
                "role": "user",
                "content":
                    system_prompt
                    + "\n\nINPUT:\n"
                    + json.dumps(
                        input_record,
                        indent=2,
                        ensure_ascii=False
                    )
            }
        ]

    return [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": json.dumps(
                input_record,
                indent=2,
                ensure_ascii=False
            )
        }
    ]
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


def _has_visible_human_subject(image_caption: str) -> bool:
    """Generic compatibility check, not pair-specific.

    It checks whether the image caption contains a likely visible human subject.
    This is intentionally broad and should later be replaced by your image parser/object detector.
    """
    image = (image_caption or "").lower()
    human_terms = [
        "person", "people", "man", "woman", "boy", "girl", "child", "kid",
        "baby", "men", "women", "group of people", "subject", "human",
    ]
    non_human_only_terms = [
        "glass", "car", "forest", "path", "road", "door", "room", "field",
        "horse", "lion", "dog", "cat", "animal", "landscape", "object",
    ]

    if any(term in image for term in human_terms):
        return True

    # If only generic non-human content appears, it should not pass.
    if any(term in image for term in non_human_only_terms):
        return False

    return False


def _contains_body_or_scene_change(text: str) -> bool:
    text = (text or "").lower()
    forbidden_terms = [
        "turn", "turning", "look toward", "looks toward", "duck", "ducking",
        "run", "running", "step", "steps", "walk", "walking", "move", "moving",
        "cover ears", "covering ears", "raise hand", "gesture", "pose", "posture",
        "add", "insert", "show a", "background", "lighting", "atmosphere", "scene mood",
        "broken", "damage", "damaged", "falling", "burning", "explosion in the background",
    ]
    allowed_face_terms = [
        "facial", "expression", "face", "eyes", "mouth", "smile", "frown", "worried",
        "concerned", "surprised", "tense", "alert", "sad", "happy", "fearful", "crying",
    ]
    return any(term in text for term in forbidden_terms) and not any(term in text for term in allowed_face_terms)


def _ensure_preservation(instruction: Optional[str]) -> Optional[str]:
    if not instruction:
        return instruction
    lower = instruction.lower()
    if "change only" not in lower and "only" not in lower:
        instruction = "Change only the visible human subject's facial expression. " + instruction
    if "preserve" not in lower and "keep" not in lower:
        instruction = instruction.rstrip(" .") + ". Preserve identity, pose, clothing, background, objects, and scene layout."
    return instruction


def normalize_facial_affect_output(
    parsed: Dict[str, Any],
    image_caption: str,
    audio_caption: str,
) -> Dict[str, Any]:
    """Generic schema repair and compatibility cleanup.

    No pair-specific mappings. It only enforces the contract that this module requires
    a visible human face/person and should edit facial expression only.
    """
    result = dict(parsed)
    valid = bool(result.get("valid", True))

    if not _has_visible_human_subject(image_caption):
        valid = False
        result["reason"] = (
            "The image caption does not indicate a visible human subject whose facial expression can be edited."
        )

    combined = " ".join(
        str(x or "") for x in [
            result.get("expression_phrase"),
            result.get("instruction_prompt"),
            result.get("target_description"),
        ]
    )
    if valid and _contains_body_or_scene_change(combined):
        valid = False
        result["reason"] = (
            "The proposed output includes body movement, scene change, object addition, or physical outcome rather than only facial affect."
        )

    result["valid"] = valid

    if not valid:
        result.update(NULL_FIELDS)
        if not result.get("reason"):
            result["reason"] = "Facial affect editing is not applicable for this image/audio pair."
        return result

    if result.get("affect_mode") not in AFFECT_MODES:
        result["affect_mode"] = "reactive_expression"

    if result.get("facial_emotion") not in FACIAL_EMOTIONS:
        result["facial_emotion"] = "neutral"

    if result.get("intensity") not in ALLOWED_INTENSITIES:
        result["intensity"] = "medium"

    if not result.get("expression_phrase"):
        result["expression_phrase"] = result["facial_emotion"]

    result["instruction_prompt"] = _ensure_preservation(result.get("instruction_prompt"))

    if not result.get("instruction_prompt"):
        result["instruction_prompt"] = (
            f"Change only the visible human subject's facial expression to {result['expression_phrase']}, "
            f"matching the audio. Preserve identity, pose, clothing, background, objects, and scene layout."
        )

    if not result.get("target_description"):
        result["target_description"] = (
            f"{image_caption}, with the visible human subject showing a {result['expression_phrase']} facial expression."
        )

    if not result.get("reason"):
        result["reason"] = "The image contains a visible human subject, and the audio supports a facial affect change."

    return result


@torch.no_grad()
def reason_facial_affect(
    tokenizer,
    model,
    audio_caption: str,
    image_caption: str = "",
    raw_audio_item: Dict[str, Any] = None,
    max_new_tokens: int = 500,
) -> Dict[str, Any]:
    input_record = {
        "audio_caption": audio_caption.strip(),
        "image_caption": image_caption.strip(),
    }

    clap = (raw_audio_item or {}).get("clap", {})
    audio_type = clap.get("audio_type", "non_music")
    
    print("\nFACIAL ROUTE AUDIO TYPE:", audio_type)

    if audio_type == "music":
        print("Using VA/CLAP music-based facial emotion mapping.")

        parsed = build_music_facial_output(
            image_caption=image_caption,
            audio_caption=audio_caption,
            clap=clap,
        )

        parsed = normalize_facial_affect_output(
            parsed,
            image_caption=image_caption,
            audio_caption=audio_caption,
        )

        parsed["input_record"] = {
            "audio_caption": audio_caption.strip(),
            "image_caption": image_caption.strip(),
            "audio_type": audio_type,
            "clap": clap,
        }

        return parsed 

    messages = build_messages(
    SYSTEM_PROMPT,
    input_record,
    tokenizer,
    )
    print("Building prompt...")
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print("Tokenizing...")
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    print("Starting generation...")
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
    parsed = normalize_facial_affect_output(parsed, image_caption, audio_caption)
    parsed["input_record"] = input_record
    return parsed


def build_test_cases():
    return [
  
      {
        "test_name": "invalid_animal_only_scene",
        "image_caption": "The image shows a young African-American man holding a microphone and singing passionately.",
        "audio_caption": "a vehicle horn honking as a crowd of people talk and cheer in the background"
    },
     {
        "test_name": "invalid_animal_only_scene",
        "image_caption": "The image shows a man working on a large machine in a factory.",
        "audio_caption": "a loud lion roar"
    },
    {
        "test_name": "invalid_animal_only_scene",
        "image_caption": "The image shows a man and a woman standing in a warehouse. ",
        "audio_caption": "a dog barks and howls"
    },

        
    ]


def main():
    parser = argparse.ArgumentParser(description="Test Qwen facial_affect_reaction reasoning.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    parser.add_argument("--output", default="qwen_facial_affect_reaction_results.json")
    parser.add_argument(
    "--model_type",
    choices=["qwen", "gemma"],
    default="qwen"
)
    args = parser.parse_args()

    set_reproducible(42)
    if args.model_type == "gemma":
        print("Loading Gemma...")
        tokenizer, model = load_gemma()
    else:
        print("Loading Qwen...")
        tokenizer, model = load_qwen(
        args.model_name,
        local_files_only=args.local_files_only,
        )

    results = []
    for case in build_test_cases():
        result = reason_facial_affect(
            tokenizer=tokenizer,
            model=model,
            audio_caption=case["audio_caption"],
            image_caption=case["image_caption"],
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

    print(f"\nSaved {len(results)} facial-affect test results to: {args.output}")


if __name__ == "__main__":
    main()
