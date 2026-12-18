"""
fusion.py

Unified controller for the audio-guided image-editing reasoning pipeline.

Current random-evaluation mode:
- Randomly samples N combinations from:
  1. router_instructions.json / .jsonl
  2. audio_repr.json
  3. image_captions.json
- Classifies each sampled user instruction.
- Calls the corresponding Qwen reasoning module.
- Prints debugging information.
- Saves all results to one JSON file.

Expected files by default:
- router_instructions.json
- audio_repr.json
- image_captions.json

Run:
python fusion.py --num_samples 50

Optional:
python fusion.py --num_samples 50 --seed 42 --output_json fusion_random50_results.json
"""

import argparse
import json
import os
import random
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import re


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Reasoning modules
from facial_emotion_reaction_qwen_updated_v2 import reason_facial_affect
from behavioural_reaction_qwen_updated import reason_behavioral_reaction
from event_addition_updated import reason_event_addition
from event_outcome_qwen_fixed import reason_event_outcome
from mood_edit_qwen_updated import reason_mood_atmosphere
from source_visualisation_qwen_fixed import reason_source_visualization
from fuse_audio_caption_event import fuse_audio_caption_and_events


EDIT_TYPES = [
    "facial_affect_reaction",
    "behavioral_reaction",
    "mood_atmosphere",
    "event_addition",
    "source_visualization",
    "event_outcome",
]


CLASSIFIER_SYSTEM_PROMPT = """
You are an instruction classifier for an audio-guided image editing system.

Given ONLY the user instruction, classify it into exactly one edit type.

Allowed edit types:

1. facial_affect_reaction
- The instruction asks to change only the subject's facial emotion or facial expression according to the audio.
- Face/expression is the main target.
- No body movement, no new object, no physical transformation.

2. behavioral_reaction
- The instruction asks the subject to react/respond to the audio through posture, gaze, attention, gesture, or movement.
- The subject responds to the sound but does not physically undergo the sound event.

3. mood_atmosphere
- The instruction asks to change the global mood, atmosphere, lighting, color tone, ambience, vibe, or emotional tone of the scene.

4. event_addition
- The instruction asks to add, insert, include, or introduce NEW visual elements, objects, effects, cues, or events corresponding to the audio.
- The original subject/object is preserved and not physically changed.
- Example: add a dog for barking, add a police car for siren, add rain effects for rain sound.

5. source_visualization
- The instruction asks to reveal, show, visualize, or make visible the source/origin/cause of the sound.
- Choose this when the goal is specifically to show what is producing the sound.
- Example: show the police car causing the siren, show the dog causing barking, show the person coughing.

6. event_outcome
- The instruction asks for the physical result, consequence, aftermath, damage, impact, or state change caused by the audio event.
- The existing visible subject/object undergoes the event or is physically affected by it.
- This is NOT adding a new object and NOT reacting emotionally.
- Examples: glass breaks, car explodes, person falls, object gets damaged, liquid spills, door slams, paper burns.

Tie-breaking rules:
- If the instruction mentions face, facial expression, or expression as the main target, choose facial_affect_reaction.
- If it says react/respond/notice/hear/behave as if hearing, choose behavioral_reaction.
- If it says mood/atmosphere/tone/lighting/ambiance/ambience/feel/vibe, choose mood_atmosphere.
- If it asks to add/insert/include/introduce new visual content related to the audio, choose event_addition.
- If it asks to show/reveal/visualize the source/origin/cause/what is making the sound/where the sound comes from, choose source_visualization.
- If it asks for consequence/aftermath/result/outcome/impact/damage/broken/falling/burning/spilling/physically affected/after the event, choose event_outcome.

Important distinction:
- event_addition = add a NEW audio-related thing.
- event_outcome = physically change an EXISTING subject/object because the audio event happened.
- source_visualization = show the source that produced the sound.
- behavioral_reaction = subject reacts to sound but does not undergo physical damage/change.

Output exactly one JSON object and nothing else.

Output schema:
{
  "edit_type": "facial_affect_reaction|behavioral_reaction|mood_atmosphere|event_addition|source_visualization|event_outcome",
  "confidence": "high|medium|low",
  "reason": "short reason"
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


def load_qwen(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", local_files_only: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=local_files_only
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
        local_files_only=local_files_only
    )

    model.eval()
    return tokenizer, model

def shorten_image_caption(image_caption, max_sentences=2):
    if not image_caption:
        return image_caption

    sentences = re.split(r'(?<=[.!?])\s+', image_caption.strip())
    return " ".join(sentences[:max_sentences]).strip()

def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load either a JSON array file or a JSONL file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty file: {path}")

    # JSON array/object
    if text[0] in "[{":
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                return obj
            if isinstance(obj, dict):
                return [obj]
        except json.JSONDecodeError:
            # Fall through to JSONL parsing.
            pass

    # JSONL
    rows = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_no}: {line}") from exc

    if not rows:
        raise ValueError(f"No valid records found in: {path}")
    return rows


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


@torch.no_grad()
def classify_instruction(tokenizer, model, instruction: str, max_new_tokens: int = 120) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": instruction.strip()},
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

    if parsed.get("edit_type") not in EDIT_TYPES:
        parsed["edit_type"] = "INVALID"
        parsed["confidence"] = "low"
        parsed["reason"] = f"Unsupported edit type. Raw response: {response}"

    return parsed


def get_image_caption(image_item: Dict[str, Any]) -> str:
    return (
        image_item.get("caption")
        or image_item.get("image_caption")
        or image_item.get("raw_caption")
        or ""
    ).strip()


def get_audio_caption(audio_item: Dict[str, Any]) -> str:
    wavcaps = audio_item.get("wavcaps", {})
    return (
        wavcaps.get("caption")
        or audio_item.get("audio_caption")
        or audio_item.get("caption")
        or ""
    ).strip()

def get_rich_audio_caption(tokenizer, model, audio_item: Dict[str, Any]) -> str:
    """
    Build rich audio caption from WavCaps + PANNs tags.
    VA/CLAP stays separate inside raw_audio_item and is still used by mood route.
    """
    try:
        fused = fuse_audio_caption_and_events(
            tokenizer=tokenizer,
            model=model,
            audio_item=audio_item,
        )
        rich_caption = fused.get("rich_audio_description", "").strip()

        if rich_caption:
            audio_item["rich_audio_fusion"] = fused
            return rich_caption

    except Exception as exc:
        audio_item["rich_audio_fusion_error"] = str(exc)

    return get_audio_caption(audio_item)
def run_reasoning_module(
    edit_type: str,
    tokenizer,
    model,
    image_caption: str,
    audio_caption: str,
    raw_audio_item: Dict[str, Any],
) -> Dict[str, Any]:
    image_caption = shorten_image_caption(image_caption, max_sentences=1)

    if edit_type == "facial_affect_reaction":
        return reason_facial_affect(
            tokenizer=tokenizer,
            model=model,
            audio_caption=audio_caption,
            image_caption=image_caption,
            raw_audio_item=raw_audio_item,
            max_new_tokens=500
        )

    if edit_type == "behavioral_reaction":
        return reason_behavioral_reaction(
            tokenizer=tokenizer,
            model=model,
            image_caption=image_caption,
            audio_caption=audio_caption,
        )

    if edit_type == "mood_atmosphere":
        return reason_mood_atmosphere(
            tokenizer=tokenizer,
            model=model,
            image_caption=image_caption,
            raw_audio_item=raw_audio_item,
        )

    if edit_type == "event_addition":
        return reason_event_addition(
            tokenizer=tokenizer,
            model=model,
            image_caption=image_caption,
            audio_caption=audio_caption,
        )

    if edit_type == "source_visualization":
        return reason_source_visualization(
            tokenizer=tokenizer,
            model=model,
            image_caption=image_caption,
            audio_caption=audio_caption,
        )

    if edit_type == "event_outcome":
        return reason_event_outcome(
            tokenizer=tokenizer,
            model=model,
            image_caption=image_caption,
            audio_caption=audio_caption,
        )

    raise ValueError(f"Unsupported edit_type: {edit_type}")


def normalize_reasoning_output(edit_type: str, reasoning_result: Dict[str, Any]) -> Dict[str, Any]:
    """Return a common wrapper around all edit-module outputs.

    The original module output is preserved in reasoning_result. This wrapper makes
    downstream saving/evaluation easier and handles valid=false consistently.
    """
    valid = bool(reasoning_result.get("valid", True))
    final_instruction = reasoning_result.get("instruction_prompt")
    target_description = reasoning_result.get("target_description")

    if not valid:
        status = "invalid_edit"
    elif not final_instruction:
        status = "missing_instruction"
    else:
        status = "success"

    return {
        "status": status,
        "valid": valid,
        "final_instruction": final_instruction,
        "target_description": target_description,
        "reason": reasoning_result.get("reason"),
    }


def compact_audio_debug(audio_item: Dict[str, Any]) -> Dict[str, Any]:
    tags = audio_item.get("panns", {}).get("tags", [])
    clap = audio_item.get("clap", {})
    return {
        "file": audio_item.get("file"),
        "audio_path": audio_item.get("audio_path"),
        "audio_caption": get_audio_caption(audio_item),
        "top_tags": [t.get("label") for t in tags[:5]],
        "valence": clap.get("valence"),
        "arousal": clap.get("arousal"),
        "mood_hint": clap.get("mood_hint"),
        "reaction_hint": clap.get("reaction_hint"),
    }


def make_one_sample(
    sample_id: int,
    rng: random.Random,
    router_items: List[Dict[str, Any]],
    audio_items: List[Dict[str, Any]],
    image_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    instruction_item = rng.choice(router_items)
    audio_item = rng.choice(audio_items)
    image_item = rng.choice(image_items)

    user_instruction = instruction_item["user_instruction"].strip()
    expected_edit_type = instruction_item.get("expected_edit_type")
    image_caption = get_image_caption(image_item)
    audio_caption = get_audio_caption(audio_item)

    if not user_instruction:
        raise ValueError("Sampled empty user_instruction")
    if not image_caption:
        raise ValueError("Sampled empty image_caption")
    if not audio_caption:
        raise ValueError("Sampled empty audio_caption")

    return {
        "sample_id": sample_id,
        "user_instruction": user_instruction,
        "expected_edit_type": expected_edit_type,
        "image_item": image_item,
        "audio_item": audio_item,
        "image_caption": image_caption,
        "audio_caption": audio_caption,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Random 50-combination fusion pipeline runner.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--local_files_only", action="store_true", default=True)
    parser.add_argument("--allow_download", action="store_true", help="Allow Hugging Face download instead of local cache only.")
    parser.add_argument("--router_json", required=True)
    parser.add_argument("--audio_json", required=True)
    parser.add_argument("--image_json", required=True)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", default="fusion_random50_results_updated.json")
    parser.add_argument("--continue_on_error", action="store_true", default=True)
    args = parser.parse_args()

    set_reproducible(args.seed)
    rng = random.Random(args.seed)

    router_items = load_json_or_jsonl(args.router_json)
    audio_items = load_json_or_jsonl(args.audio_json)
    image_items = load_json_or_jsonl(args.image_json)

    print("Loaded datasets:")
    print(f"  router instructions: {len(router_items)}")
    print(f"  audio representations: {len(audio_items)}")
    print(f"  image captions: {len(image_items)}")
    print(f"  random samples to generate: {args.num_samples}")

    print("\nLoading Qwen model...")
    tokenizer, model = load_qwen(args.model_name, local_files_only=(not args.allow_download))

    results: List[Dict[str, Any]] = []

    for sample_id in range(1, args.num_samples + 1):
        sample = make_one_sample(
            sample_id=sample_id,
            rng=rng,
            router_items=router_items,
            audio_items=audio_items,
            image_items=image_items,
        )

        print("\n" + "=" * 90)
        print(f"SAMPLE {sample_id}/{args.num_samples}")
        print("=" * 90)
        print(f"Image caption     : {sample['image_caption']}")
        print(f"Audio caption     : {sample['audio_caption']}")
        print(f"User instruction  : {sample['user_instruction']}")
        print(f"Expected edit type: {sample.get('expected_edit_type')}")

        output_record: Dict[str, Any] = {
            "sample_id": sample_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "image_path": sample["image_item"].get("image_path"),
            "image_caption": sample["image_caption"],
            "audio_file": sample["audio_item"].get("file"),
            "audio_path": sample["audio_item"].get("audio_path"),
            "audio_caption": sample["audio_caption"],
            "audio_debug": compact_audio_debug(sample["audio_item"]),
            "user_instruction": sample["user_instruction"],
            "expected_edit_type": sample.get("expected_edit_type"),
        }

        try:
            classification = classify_instruction(tokenizer, model, sample["user_instruction"])
            predicted_edit_type = classification["edit_type"]

            print("\nDEBUG: EDIT CLASSIFICATION")
            print(json.dumps(classification, indent=2, ensure_ascii=False))

            output_record["classification"] = classification
            output_record["predicted_edit_type"] = predicted_edit_type
            output_record["classification_correct"] = (
                predicted_edit_type == sample.get("expected_edit_type")
            )

            if predicted_edit_type == "INVALID":
                raise ValueError("Classifier returned INVALID edit type")

            rich_audio_caption = get_rich_audio_caption(
            tokenizer=tokenizer,
            model=model,
            audio_item=sample["audio_item"],
            )

            output_record["original_audio_caption"] = sample["audio_caption"]
            output_record["rich_audio_caption"] = rich_audio_caption
            output_record["rich_audio_fusion"] = sample["audio_item"].get("rich_audio_fusion")

            reasoning_result = run_reasoning_module(
                edit_type=predicted_edit_type,
                tokenizer=tokenizer,
                model=model,
                image_caption=sample["image_caption"],
                audio_caption=rich_audio_caption,
                raw_audio_item=sample["audio_item"],
            )

            normalized = normalize_reasoning_output(predicted_edit_type, reasoning_result)
            final_instruction = normalized["final_instruction"]
            target_description = normalized["target_description"]

            output_record.update({
                "status": normalized["status"],
                "valid_edit": normalized["valid"],
                "invalid_reason": None if normalized["valid"] else normalized["reason"],
                "reasoning_result": reasoning_result,
                "final_instruction": final_instruction,
                "target_description": target_description,
            })

            print("\nFINAL EDIT STATUS")
            print(normalized["status"])
            print("\nFINAL EDIT INSTRUCTION")
            print(final_instruction)
            print("\nTARGET DESCRIPTION")
            print(target_description)

        except Exception as exc:
            output_record.update({
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(),
            })
            print("\nERROR")
            print(f"{type(exc).__name__}: {exc}")
            if not args.continue_on_error:
                results.append(output_record)
                break

        results.append(output_record)

        # Save incrementally so progress is not lost if generation crashes later.
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    successful = sum(1 for r in results if r.get("status") == "success")
    invalid_edits = sum(1 for r in results if r.get("status") == "invalid_edit")
    missing_instructions = sum(1 for r in results if r.get("status") == "missing_instruction")
    failed = sum(1 for r in results if r.get("status") == "error")
    correct = sum(1 for r in results if r.get("classification_correct") is True)
    classified = sum(1 for r in results if "classification_correct" in r)

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "num_requested": args.num_samples,
        "num_results": len(results),
        "successful": successful,
        "invalid_edits": invalid_edits,
        "missing_instructions": missing_instructions,
        "failed": failed,
        "classification_accuracy_on_sampled_router_labels": round(correct / classified, 4) if classified else None,
        "output_json": args.output_json,
    }

    summary_path = str(Path(args.output_json).with_name(Path(args.output_json).stem + "_summary.json"))
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print("RUN SUMMARY")
    print("=" * 90)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved full results to: {args.output_json}")
    print(f"Saved summary to     : {summary_path}")


if __name__ == "__main__":
    main()
