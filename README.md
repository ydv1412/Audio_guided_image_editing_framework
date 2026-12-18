# Audio-Guided Image Editing through Intent Routing and Specialised Multimodal Reasoning

**Master’s thesis project — Shri Prakash Yadav**  
University of Naples Federico II · Research conducted at VisionLab, Sapienza University of Rome

**Supervisors:** Prof. Silvia Rossi, Prof. Maria De Marsico and Prof. Marco Raoul Marini

## Overview

How should the same sound influence an existing image when the user asks for different visual changes?

An animal’s roar could guide a facial expression, a defensive posture, or the addition of a sound-producing animal. The appropriate operation depends on the user’s instruction, the image context and the available audio evidence.

This project implements a modular framework that takes a **reference image, an audio clip and a user instruction**, selects one of six specialised editing pathways, and generates a detailed editing instruction with preservation constraints.

> **What this repository provides:** a local Gradio application for image/audio analysis, intent routing, specialised reasoning and editing-prompt generation. It returns an editing instruction and a target description. The hosted **Qwen-Image-Edit-2511** backend used to produce the thesis images is a separate stage and is not integrated into this release. Automatic sequential editing is also not included.

## Thesis

[Read the master’s thesis (Google Drive)](https://drive.google.com/file/d/10ZFZ7Lean1BH-CGe099KcVSI3aUAZmlw/view?usp=sharing)

## Final architecture

![Final framework modules and information flow](assets/final-architecture.png)

The figure shows the full thesis workflow, including the separately hosted image-editing backend and human evaluation. The application in this repository implements representation extraction, routing, reasoning and prompt generation.

## Example: Facial Affect

A thesis example using an animal-roar audio clip and the instruction: **“Change only the subject’s expression according to the audio.”**

| Reference image | Edited image |
| --- | --- |
| ![Reference portrait](assets/facial-affect-reference.png) | ![Facial-affect edit from the thesis](assets/facial-affect-edited.png) |

**Generated editing prompt:**

> Change only the visible woman’s facial expression to terrified and alarmed, as if reacting to a loud roar from an animal. Preserve her identity, pose, attire, and close-up portrait setting.

The edited image was produced in the thesis using the separate hosted Qwen image-editing backend. It is an illustrative result, rather than a guarantee of output quality.

## Six editing pathways

| Pathway | Intended visual operation | Example user instruction |
| --- | --- | --- |
| Facial Affect | Change an existing subject’s facial expression | “Change only the subject’s expression according to the audio.” |
| Behavioural Reaction | Change posture, gesture or attention | “Adjust the subject’s behaviour according to the audio.” |
| Mood and Atmosphere | Change the scene’s lighting, colour and atmosphere | “Adjust the overall atmosphere according to the audio.” |
| Event Addition | Add audio-related visual content | “Add visual elements corresponding to the audio.” |
| Source Visualisation | Make the sound-producing source visible | “Show the source of the sound in the image.” |
| Event Outcome | Depict a physical consequence of the audible event | “Show the subject or object being physically affected by the event.” |

These are different editing objectives, although their permitted visual changes can overlap. For example, adding audio-related content may also introduce the sound source.

## Architecture and models

| Component | Model or method | Role |
| --- | --- | --- |
| Image representation | Florence-2 | Caption the reference image |
| Audio captioning | WavCaps-associated HTSAT/BART captioner | Produce a semantic audio description |
| Sound-event prediction | PANNs | Predict audio event classes |
| Affective and music cues | CLAP | Derive valence–arousal cues through audio–text comparisons and obtain music-related cues |
| Semantic audio fusion | Qwen2.5-1.5B-Instruct | Combine the audio caption and event evidence |
| Intent routing | Qwen2.5-1.5B-Instruct | Select a pathway using **only the user instruction** |
| Specialised reasoning | Route-specific prompts and rules with Qwen2.5-1.5B-Instruct | Interpret relevant evidence and construct the editing instruction |
| Image editing in the thesis | Hosted Qwen-Image-Edit-2511 | Apply the generated instruction to the reference image; **external to this release** |

The selected pathway uses its relevant image/audio inputs and preservation rules. Individual modules consume different inputs; the original user instruction is used for classification and is not directly forwarded to every reasoning module. CLAP-derived valence–arousal values are affective cues, rather than calibrated predictions from a supervised emotion regressor.

The modular design separates representation extraction, routing, reasoning and editing, allowing components to be replaced without redesigning the entire framework.

## Thesis evaluation

The following results describe the **thesis experiments**, not a new evaluation of this packaged release.

- **Intent routing:** 92 of 96 instructions classified correctly (**95.83% accuracy**, macro F1 **0.9575**).
- **Human study:** 26 unique editing cases, 23 external evaluators and 34 questionnaire submissions.
- **Prompt quality:** mean **4.42/5**, from 476 valid prompt ratings.

The thesis also explored two-step sequential edits, including Behavioural Reaction followed by Facial Affect. These experiments should be distinguished from the single-pathway application released here.

## Run the application

### 1. Prepare the environments

The implementation uses two separate Python environments:

| Environment | Purpose | Recorded Transformers version |
| --- | --- | --- |
| Main environment (originally `MML`) | Gradio, audio processing, Qwen routing and reasoning | 5.0.0 |
| Florence environment (originally `florence2`) | Florence-2 image captioning | 4.49.0 |

Python 3.10 was used. Start with the existing working environments if available. The selected dependencies are recorded in `requirements-mml.txt` and `requirements-florence.txt`; these are **not verified fresh-install lockfiles**. Choose PyTorch builds appropriate for the hardware and install the dependencies required by the external WavCaps checkout.

### 2. Configure local paths

Copy `config.example.json` to `config.local.json` and set:

- The main environment’s Python executable.
- The Florence environment’s Python executable.
- The existing WavCaps `captioning` directory.
- The audio-captioning checkpoint path.

Keep `config.local.json` private to the local machine. Upload only `config.example.json` when sharing the project.

### 3. Launch

From the repository folder:

```bash
conda activate MML
python app.py
```

If the main environment has a different name, activate that environment instead.

Open the local URL printed by Gradio, upload an image and audio clip, enter a supported editing instruction, and click **Generate Final Prompt**. The interface displays intermediate captions and the generated editing prompt. No sample media are bundled.

Qwen loads on the first request. Set `qwen_local_files_only` to `true` to require cached Qwen weights, or `false` to allow missing files to be downloaded. Other components may also need network access or cached assets. The first request can take longer while models load.

### External WavCaps dependency

This repository includes a captioning wrapper, but does **not** redistribute the external WavCaps model implementation or checkpoint. Configure an existing checkout containing `captioning/models/bart_captioning.py` and its dependencies.

The checkpoint used in the original application was named `HTSAT_AudioCaps_Spider_48_5.pt`. Its filename alone does not establish a verified download source. Depending on the checkout and configuration, the encoder may also load `pretrained_models/audio_encoder/HTSAT.ckpt` or CNN weights. Preserve the existing working assets when reproducing the original setup.

The precise upstream source revision and checkpoint provenance remain to be documented; a fully independent setup cannot yet be reproduced from this repository alone.

## Code organisation

| File | Purpose |
| --- | --- |
| `app.py` | Gradio interface, subprocess orchestration and representation caching |
| `config.py`, `config.example.json` | Local execution configuration |
| `fusion_final_update_v2.py` | Model loading, routing, pathway dispatch and output normalisation |
| `fuse_audio_caption_event.py` | Semantic audio caption/event fusion |
| Six route-specific modules | Specialised reasoning prompts and preservation rules |
| `Florance2_captioning.py` | Florence-2 image captioning |
| `wavcaps_caption.py` | External audio-captioner wrapper |
| `panns_tags.py` | PANNs sound-event prediction |
| `VA_CLAP3.py` | CLAP-derived affective and music cues |
| `requirements-mml.txt`, `requirements-florence.txt` | Selected environment dependencies |

The fusion module also accepts precomputed JSON inputs. Run `python fusion_final_update_v2.py --help` for the required arguments. Evaluation datasets and model weights are not bundled.

## Limitations

- Captioning and sound-event errors can propagate into the generated instructions.
- Prompts may introduce unsupported scene details or propose unrequested additions. Preservation rules do not guarantee faithful output.
- The thesis evaluation used a relatively small set of cases and evaluators.
- New object placement and physical-state changes remain challenging for the editing stage.
- Unrestricted compound instructions and reliable automatic decomposition remain open work.
- This application generates prompts; it neither renders nor verifies edited images.
- Path-based caches assume that file contents do not change at the same path.

## Validation status

The author has confirmed that the application runs and generates outputs in the existing Windows research environments. Output quality remains variable. A clean installation on a new machine has not yet been verified.

Python syntax and local module interfaces were checked during packaging. These checks do not establish reproduction of the thesis results.

## Acknowledgements and licensing

This work was completed with guidance from the thesis supervisors at the University of Naples Federico II and VisionLab, Sapienza University of Rome.

The framework uses Qwen, Florence-2, CLAP, PANNs and a WavCaps-associated captioner. Third-party software, model weights and datasets remain subject to their respective terms. No project-wide software license has been selected yet.
