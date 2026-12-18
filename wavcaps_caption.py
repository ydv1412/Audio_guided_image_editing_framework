#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, os
import numpy as np
import torch, torch.nn.functional as F
import librosa
from models.bart_captioning import BartCaptionModel

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    parser = argparse.ArgumentParser(description="WavCaps baseline captioning (N candidates, no prefix)")
    parser.add_argument("--ckpt", required=True, help="Path to captioning checkpoint (.pt)")
    parser.add_argument("--wav", required=True, help="Path to input audio file (.wav)")
    parser.add_argument("--beams", "--beam", dest="beams", type=int, default=3, help="Beam size")
    parser.add_argument("--n_captions", type=int, default=1, help="Number of captions to return")
    parser.add_argument("--save_json", default="", help="Optional path to save the JSON result")
    parser.add_argument("--sample", action="store_true", help="Use nucleus sampling for diverse captions")

    args = parser.parse_args()

    # Load checkpoint
    cp = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    config = cp.get("config", {})
    config["device"] = "cpu"
    config.setdefault("audio_encoder_args", {})
    config["audio_encoder_args"]["skip_pretrain"] = True

    model = BartCaptionModel(config)
    model.load_state_dict(cp["model"], strict=False)
    model.eval()

    # Load / pad audio
    waveform, _ = librosa.load(args.wav, sr=32000, mono=True)
    x = torch.tensor(waveform, dtype=torch.float32)
    max_len = 32000 * (10 if config["audio_encoder_args"].get("model_arch") == "transformer" else 30)
    x = x[:max_len] if len(x) > max_len else F.pad(x, (0, max_len - len(x)))
    x = x.unsqueeze(0)

    # ---------- Generate N captions ----------
    with torch.no_grad():
        audio_embs = model.forward_encoder(x)  # (B, T, d)
        enc_out = model.decoder.model.encoder(inputs_embeds=audio_embs, return_dict=True)

        # Ensure pad token
        if getattr(model.decoder.config, "pad_token_id", None) is None and getattr(model.tokenizer, "pad_token_id", None) is not None:
            model.decoder.config.pad_token_id = model.tokenizer.pad_token_id

        # Start token
        start_id = getattr(model.decoder.config, "decoder_start_token_id", None)
        if start_id is None:
            start_id = getattr(model.tokenizer, "bos_token_id", None)
        if start_id is None:
            start_id = getattr(model.tokenizer, "eos_token_id", None)
        if start_id is None:
            raise ValueError("No decoder_start_token_id / bos_token_id / eos_token_id available.")

        device = getattr(model, "device", audio_embs.device)
        dec_inp  = torch.full((x.size(0), 1), start_id, dtype=torch.long, device=device)
        dec_attn = torch.ones_like(dec_inp)
        beams = max(1, max(args.beams, args.n_captions))
        groups = 1
        diversity = 0.0

        gen_kwargs = dict(
    encoder_outputs=enc_out,
    decoder_input_ids=dec_inp,
    decoder_attention_mask=dec_attn,
    max_new_tokens=32,
    no_repeat_ngram_size=3,
        )

        if args.sample:
            # diverse, creative candidates
            gen_kwargs.update(
                do_sample=True,
                top_p=0.9,
                temperature=0.9,
                num_beams=1,
                num_return_sequences=args.n_captions,
            )
        else:
            gen_kwargs.update(
                do_sample=False,
                num_beams=beams,
                num_return_sequences=args.n_captions,
                early_stopping=True,
                repetition_penalty=1.05,
            )


        out_ids = model.decoder.generate(**gen_kwargs )


    captions = [c.strip() for c in model.tokenizer.batch_decode(out_ids, skip_special_tokens=True)]
    # de-dup while preserving order
    seen = set()
    captions = [c for c in captions if not (c in seen or seen.add(c))]

    result = {"captions": captions}
    print("Path: {}".format(args.wav))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
