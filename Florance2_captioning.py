import argparse
import re
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM


def remove_uncertain_and_age(text: str) -> str:
    # Remove weak/guessy phrases
    text = re.sub(r"\b(probably|maybe|seems|appears|likely)\b", "", text, flags=re.I)

    # Remove age guesses like "6-7 years old", "7 year old", etc.
    text = re.sub(r"\b\d+\s*[-–]\s*\d+\s*years?\s*old\b", "", text, flags=re.I)
    text = re.sub(r"\b\d+\s*years?\s*old\b", "", text, flags=re.I)

    # Cleanup double spaces
    text = re.sub(r"\s{2,}", " ", text).strip(" ,.-")
    return text


@torch.no_grad()
def florence2_caption(image_path: str,
                      model_name: str = "microsoft/florence-2-base",
                      task: str = "<MORE_DETAILED_CAPTION>",
                      max_new_tokens: int = 128):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(device).eval()

    image = Image.open(image_path).convert("RGB")

    inputs = processor(text=task, images=image, return_tensors="pt").to(device)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=3,
        no_repeat_ngram_size=3,
        early_stopping=True,
    )

    raw = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    # Some Florence outputs include the task token or extra formatting; clean lightly
    cleaned = raw.replace(task, "").strip()
    cleaned = remove_uncertain_and_age(cleaned)

    return raw, cleaned, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="microsoft/florence-2-base")
    ap.add_argument("--task", default="<MORE_DETAILED_CAPTION>",
                    help="Use <CAPTION>, <DETAILED_CAPTION>, or <MORE_DETAILED_CAPTION>")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    args = ap.parse_args()

    raw, cleaned, device = florence2_caption(
        image_path=args.image,
        model_name=args.model,
        task=args.task,
        max_new_tokens=args.max_new_tokens,
    )

    print("Device:", device)
    print("Raw:", raw)
    print("Cleaned:", cleaned)


if __name__ == "__main__":
    main()
