import json
import re
import subprocess
import os
from pathlib import Path

import gradio as gr

from fusion_final_update_v2 import (
    load_qwen,
    classify_instruction,
    get_audio_caption,
    get_rich_audio_caption,
    run_reasoning_module,
    normalize_reasoning_output,
    compact_audio_debug,
)
# =========================
# PATH CONFI
# =========================

from functools import lru_cache
from config import (
    PY_MML, PY_FLORENCE, WORKDIR_MML, WORKDIR_FLORENCE,
    WAVCAPS_CKPT, FLORENCE_SCRIPT, WAVCAPS_SCRIPT, PANNS_SCRIPT,
    VA_SCRIPT, QWEN_LOCAL_ONLY, wavcaps_workdir,
)

# Add only examples you are permitted to redistribute.
SAMPLE_IMAGES = {}
SAMPLE_AUDIOS = {}
SAMPLE_INSTRUCTIONS = {
    "Facial expression": "Adjust the facial expression according to the audio.",
    "Behavioral reaction": "Make the subject react naturally to the sound.",
    "Mood atmosphere": "Change the mood and atmosphere to match the audio.",
    "Event addition": "Add visual elements corresponding to the audio.",
    "Source visualization": "Show the source of the sound.",
    "Event outcome": "Show the physical outcome of the audio event.",
}
DEFAULT_INSTRUCTION = "Event addition"

GALLERY_ITEMS = [(path, name) for name, path in SAMPLE_IMAGES.items()]

# =========================
# LOAD QWEN ONCE
# =========================

@lru_cache(maxsize=1)
def get_qwen():
    return load_qwen(local_files_only=QWEN_LOCAL_ONLY)

# =========================
# HELPERS
# =========================

def run_cmd(cmd, cwd):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd) + os.pathsep + env.get("PYTHONPATH", "")
    p = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed:\n{' '.join(cmd)}\n\nSTDOUT:\n{p.stdout}\n\nSTDERR:\n{p.stderr}"
        )

    return p.stdout


def extract_last_json(text):
    matches = re.findall(r"\{[\s\S]*\}", text)
    if not matches:
        return {}
    return json.loads(matches[-1])


def run_single_case_with_fusion_final(tokenizer, model, image_caption, user_instruction, raw_audio_item):
    original_audio_caption = get_audio_caption(raw_audio_item)

    if raw_audio_item.get("rich_audio_caption"):
        rich_audio_caption = raw_audio_item["rich_audio_caption"]
        print("Rich audio unchanged → using cached rich audio caption.")
    else:
        print("Computing rich audio caption.")
        rich_audio_caption = get_rich_audio_caption(
            tokenizer=tokenizer,
            model=model,
            audio_item=raw_audio_item,
        )
        raw_audio_item["rich_audio_caption"] = rich_audio_caption

    print("\nORIGINAL AUDIO CAPTION:", original_audio_caption)
    print("RICH AUDIO CAPTION:", rich_audio_caption)

    classification = classify_instruction(
        tokenizer=tokenizer,
        model=model,
        instruction=user_instruction,
    )

    predicted_edit_type = classification["edit_type"]

    reasoning_result = run_reasoning_module(
        edit_type=predicted_edit_type,
        tokenizer=tokenizer,
        model=model,
        image_caption=image_caption,
        audio_caption=rich_audio_caption,
        raw_audio_item=raw_audio_item,
    )

    normalized = normalize_reasoning_output(predicted_edit_type, reasoning_result)

    return {
        "image_caption": image_caption,
        "audio_caption": rich_audio_caption,
        "original_audio_caption": original_audio_caption,
        "rich_audio_caption": rich_audio_caption,
        "rich_audio_fusion": raw_audio_item.get("rich_audio_fusion"),
        "audio_debug": compact_audio_debug(raw_audio_item),
        "user_instruction": user_instruction,
        "classification": classification,
        "predicted_edit_type": predicted_edit_type,
        "status": normalized["status"],
        "valid_edit": normalized["valid"],
        "reasoning_result": reasoning_result,
        "final_instruction": normalized["final_instruction"],
        "target_description": normalized["target_description"],
    }


def run_florence_caption(image_path):
    stdout = run_cmd(
        [
            PY_FLORENCE,
            FLORENCE_SCRIPT,
            "--image",
            image_path,
        ],
        cwd=WORKDIR_FLORENCE,
    )

    cleaned = ""
    raw = ""

    for line in stdout.splitlines():
        if line.startswith("Raw:"):
            raw = line.replace("Raw:", "", 1).strip()
        if line.startswith("Cleaned:"):
            cleaned = line.replace("Cleaned:", "", 1).strip()

    return cleaned or raw


def run_wavcaps(audio_path):
    stdout = run_cmd(
        [
            PY_MML,
            WAVCAPS_SCRIPT,
            "--ckpt",
            WAVCAPS_CKPT,
            "--wav",
            audio_path,
            "--n_captions",
            "1",
        ],
        cwd=wavcaps_workdir(),
    )

    obj = extract_last_json(stdout)
    captions = obj.get("captions", [])
    caption = captions[0] if captions else ""

    return {
        "caption": caption,
        "raw": obj,
    }


def run_panns(audio_path):
    stdout = run_cmd(
        [
            PY_MML,
            PANNS_SCRIPT,
            audio_path,
            "--topk",
            "10",
        ],
        cwd=WORKDIR_MML,
    )

    tags = []
    for line in stdout.splitlines():
        m = re.match(r"^(.*)\s+mean=(\d+\.\d+)\s+pres=(\d+\.\d+)", line.strip())
        if m:
            tags.append(
                {
                    "label": m.group(1).strip(),
                    "mean_prob": float(m.group(2)),
                    "presence": float(m.group(3)),
                }
            )

    return {"tags": tags}


def run_va_clap(audio_path):
    stdout = run_cmd(
        [
            PY_MML,
            VA_SCRIPT,
            "--audio",
            audio_path,
            "--topk",
            "5",
            "--json",
        ],
        cwd=WORKDIR_MML,
    )

    return extract_last_json(stdout)


def build_audio_representation(audio_path):
    wavcaps = run_wavcaps(audio_path)
    panns = run_panns(audio_path)
    clap = run_va_clap(audio_path)

    return {
        "file": Path(audio_path).name,
        "audio_path": audio_path,
        "audio_caption": wavcaps.get("caption", ""),
        "wavcaps": {
            "caption": wavcaps.get("caption", ""),
            "raw": wavcaps.get("raw", {}),
        },
        "panns": panns,
        "clap": clap,
    }


def run_full_pipeline_cached(
    image_path,
    audio_path,
    user_instruction,
    image_cache,
    audio_cache,
):
    if not image_path:
        return {"error": "Please provide an image."}, "", "", "", image_cache, audio_cache

    if not audio_path:
        return {"error": "Please provide an audio file."}, "", "", "", image_cache, audio_cache

    if not user_instruction or not user_instruction.strip():
        return {"error": "Please provide a user instruction."}, "", "", "", image_cache, audio_cache

    # Image changed? recompute. Otherwise preserve.
    if image_cache and image_cache.get("image_path") == image_path:
        image_caption = image_cache["image_caption"]
        print("Image unchanged → using cached Florence caption.")
    else:
        print("Image changed → computing Florence caption.")
        image_caption = run_florence_caption(image_path)
        image_cache = {
            "image_path": image_path,
            "image_caption": image_caption,
        }

    # Audio changed? recompute. Otherwise preserve.
    if audio_cache and audio_cache.get("audio_path") == audio_path:
        audio_repr = audio_cache["audio_repr"]
        print("Audio unchanged → using cached audio representation.")
    else:
        print("Audio changed → computing WavCaps + PANNs + VA.")
        audio_repr = build_audio_representation(audio_path)
        audio_cache = {
            "audio_path": audio_path,
            "audio_repr": audio_repr,
        }

    tokenizer, model = get_qwen()
    result = run_single_case_with_fusion_final(
        tokenizer=tokenizer,
        model=model,
        image_caption=image_caption,
        user_instruction=user_instruction,
        raw_audio_item=audio_repr,
    )

    return (
        result,
        image_caption,
        result.get("rich_audio_caption", audio_repr.get("audio_caption", "")),
        result.get("final_instruction", ""),
        image_cache,
        audio_cache,
    )

def load_audio_choice(choice):
    return SAMPLE_AUDIOS.get(choice)


def load_instruction_choice(choice):
    return SAMPLE_INSTRUCTIONS.get(choice, "")


def gallery_select(evt: gr.SelectData):
    return GALLERY_ITEMS[evt.index][0]


# =========================
# GRADIO UI
# =========================

with gr.Blocks(title="Audio-Guided Image Editing Demo") as demo:
    gr.Markdown("# Audio-Guided Image Editing Demo")
    gr.Markdown(
        "Upload/select an image, audio, and instruction. The system extracts representations, routes the edit, and generates the final prompt."
    )

    with gr.Row():
        image_input = gr.Image(
            label="Input Image",
            type="filepath",
            value=None,
        )

        audio_input = gr.Audio(
            label="Input Audio",
            type="filepath",
            value=None,
        )

    user_instruction = gr.Textbox(
        label="User Instruction",
        value=SAMPLE_INSTRUCTIONS[DEFAULT_INSTRUCTION],
        lines=3,
    )

    gr.Markdown(
        """
## Sample Images
Click any thumbnail below to instantly select it as the input image.
"""
    )

    sample_gallery = gr.Gallery(
        label=None,
        value=GALLERY_ITEMS,
        columns=6,
        height=140,
        object_fit="contain",
        allow_preview=False,
    )

    sample_gallery.select(
        fn=gallery_select,
        outputs=image_input,
    )

    gr.Markdown("## Choose audio and instruction")

    with gr.Row():
        audio_choice = gr.Dropdown(
            choices=list(SAMPLE_AUDIOS.keys()),
            value=None,
            label="Choose Sample Audio",
            type="value",
        )

        instruction_choice = gr.Dropdown(
            choices=list(SAMPLE_INSTRUCTIONS.keys()),
            value=DEFAULT_INSTRUCTION,
            label="Choose Sample Instruction",
            type="value",
        )

    audio_choice.change(
        fn=load_audio_choice,
        inputs=audio_choice,
        outputs=audio_input,
    )

    instruction_choice.change(
        fn=load_instruction_choice,
        inputs=instruction_choice,
        outputs=user_instruction,
    )

    run_button = gr.Button("Generate Final Prompt")

    with gr.Row():
        image_caption_out = gr.Textbox(label="Florence-2 Image Caption", lines=3)
        audio_caption_out = gr.Textbox(label="Fused Semantic Audio Caption", lines=3)

    final_prompt_out = gr.Textbox(label="Final Editing Prompt", lines=5)
    output_json = gr.JSON(label="Full Fusion Output")
    image_cache_state = gr.State(value=None)
    audio_cache_state = gr.State(value=None)
    run_button.click(
    fn=run_full_pipeline_cached,
    inputs=[
        image_input,
        audio_input,
        user_instruction,
        image_cache_state,
        audio_cache_state,
    ],
    outputs=[
        output_json,
        image_caption_out,
        audio_caption_out,
        final_prompt_out,
        image_cache_state,
        audio_cache_state,
    ],
)


if __name__ == "__main__":
    demo.launch()
