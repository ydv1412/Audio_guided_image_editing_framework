# Preparation notes

- Original uploaded files were left unchanged.
- Renamed `xx(2).py` to `app.py` and removed upload-number suffixes from module names.
- Renamed audio caption wrapper `test.py` to `wavcaps_caption.py` and matched CLAP filename case.
- Replaced personal absolute paths with local JSON configuration; omitted sample media paths.
- Moved Qwen loading to a cached first-request function and added a launch guard.
- Kept WavCaps as an external source dependency; its model code is not bundled.
- Kept all six pathway prompts unchanged.
- Corrected UI output label: displayed audio text is the fused semantic caption.
- Changed batch fusion input paths to required command-line arguments.
- No image-editor integration or sequential planner was added.
- Dependency pins originate from the supplied exports; runtime compatibility remains to be verified on the original machine.

Next validation: copy configuration, run `python app.py` in MML, upload one image/audio pair and confirm captions, route and final prompt. Preserve errors if any for diagnosis.

- Removed a hard-coded Hugging Face credential. Revoke the exposed token and use an environment variable or Hugging Face login for a replacement.

- Removed a hard-coded Hugging Face credential. Revoke the exposed token and use an environment variable or Hugging Face login for a replacement.
