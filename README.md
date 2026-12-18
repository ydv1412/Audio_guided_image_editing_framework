# Audio-Guided Image Editing through Intent Routing

Master’s thesis project by Shri Prakash Yadav, University of Naples Federico II, with research conducted at VisionLab, Sapienza University of Rome.

This modular framework interprets an audio clip, a reference image and a user instruction to select a specialised editing pathway and generate a detailed image-editing instruction.

**Release scope:** this code provides the Gradio interface, image/audio representation extraction, instruction routing, specialised reasoning and prompt generation. It returns an editing instruction and target description. The hosted Qwen-Image-Edit backend used in the thesis is not integrated into this application. Automatic sequential editing is not included in this release.

## Pipeline

1. Florence-2 describes the reference image.
2. A WavCaps-associated captioning model describes the audio; PANNs supplies sound-event predictions.
3. Qwen fuses caption and event evidence. CLAP-derived valence/arousal and music-related cues remain separately available.
4. Qwen2.5-1.5B-Instruct classifies the **user instruction only** into one of six routes.
5. The selected route generates an editing instruction and target description using its relevant inputs and preservation rules.

Routes: Facial Affect, Behavioural Reaction, Mood and Atmosphere, Event Addition, Source Visualisation, Event Outcome. The original route prompts and reasoning logic are retained. Individual modules consume different inputs; the original instruction is used for classification and is not forwarded directly to every reasoning module.

## Setup with your existing working environments (recommended first)

1. Extract this folder. Keep your original research folder as a backup.
2. Copy `config.example.json` to `config.local.json` and enter your two Python executable paths, existing WavCaps `captioning` directory, and captioning checkpoint path.
3. Run from this folder in Anaconda Prompt:

```bash
conda activate MML
python app.py
```

4. Open the local Gradio URL, upload an image and audio clip, enter an instruction, and click **Generate Final Prompt**.

No sample media are bundled. Upload your own files. Qwen is loaded on the first request. With `qwen_local_files_only: false`, Hugging Face may download missing model files; set it to `true` to require cached Qwen weights. Florence, CLAP and the WavCaps decoder/tokenizer may also require cached assets or network access. PANNs downloads its checkpoint and class labels if absent.

### External WavCaps dependency

The existing WavCaps source tree must contain `captioning/models/bart_captioning.py` and its dependencies. The captioning subprocess runs with that directory as its working directory and Python import path. **The third-party model implementation and weights are not redistributed in this repository.** Use the same WavCaps checkout and checkpoint as your working experiment. The original source URL/revision and license still need to be recorded before this release can claim fully reproducible external setup.

The checkpoint filename used in the original app was `HTSAT_AudioCaps_Spider_48_5.pt`. Filename alone does not establish a verified download source. Supply your trusted local checkpoint through configuration.

## Dependencies and environments

The original implementation used separate environments because the supplied exports report different Transformers versions: **5.0.0 for MML** and **4.49.0 for Florence-2**. Do not combine them into one environment without testing.

- `requirements-mml.txt` and `requirements-florence.txt`: selected runtime dependencies, pinned from your supplied exports. These are preparation candidates, not a verified fresh-install lockfile. Install external WavCaps requirements as appropriate for your checkout.
- `environments/requirements-*-original.txt`: complete Windows Conda package inventories, converted to UTF-8. These are records, **not pip requirements files**. They include Conda build strings and pip-installed entries; do not assume `conda create --file` can recreate all entries without additional pip installation.

For new environments, match Python 3.10 and select PyTorch builds suitable for your hardware. Full inference has not been tested in a fresh environment. The two example Python paths may also be replaced with absolute virtual-environment interpreter paths on other systems.

## Files

- `app.py`: Gradio UI, subprocess orchestration and per-session representation caches.
- `config.py`, `config.example.json`: portable execution settings.
- `fusion_final_update_v2.py`: model loading, audio fusion, routing, dispatch and output normalisation.
- Six route-specific modules: original specialised reasoning prompts.
- `fuse_audio_caption_event.py`: semantic caption/event fusion.
- `Florance2_captioning.py`, `wavcaps_caption.py`, `panns_tags.py`, `VA_CLAP3.py`: representation scripts.

The fusion module also supports experiments using precomputed JSON inputs. Use `python fusion_final_update_v2.py --help` for its required input paths; no evaluation datasets are bundled.

## Limitations

Captioning or event errors can propagate into generated prompts. Prompt constraints do not guarantee faithful output, and this application does not verify rendered edits. Path-based caches assume file contents do not change at the same path. Large models require suitable memory and downloading assets can take time.

## Credits and licensing

Thesis supervisors: Prof. Silvia Rossi, Prof. Maria De Marsico and Prof. Marco Raoul Marini.

The project uses Qwen, Florence-2, CLAP, PANNs and WavCaps-associated models. Third-party code and weights retain their own terms. No project-wide software license has been selected for this prepared release. WavCaps model source files supplied during preparation are intentionally excluded pending provenance/license documentation.

## Validation status

Python syntax and local module interfaces were checked during preparation. Model weights were not loaded and end-to-end inference has not yet been verified. Run one real image/audio case on your original machine before publishing it as a working release.

External WavCaps note: depending on checkpoint configuration and the existing checkout, its encoder may also load `pretrained_models/audio_encoder/HTSAT.ckpt` or CNN weights. Keep the existing working directory/assets intact for the first validation. The wrapper retains the original loading logic.

External WavCaps note: depending on checkpoint configuration and the existing checkout, its encoder may also load `pretrained_models/audio_encoder/HTSAT.ckpt` or CNN weights. Keep the existing working directory/assets intact for the first validation. The wrapper retains the original loading logic.
