# ComfyUI MusicGen Local

A lightweight ComfyUI custom node for text-to-music generation with Hugging Face MusicGen Small, loaded from a local Transformers checkpoint.

## Features
- Local-only checkpoint loading; no model weights are downloaded.
- CPU, CUDA, or automatic device selection.
- Prompt, duration, seed, and guidance-scale controls.
- Standard ComfyUI `AUDIO` output.
- Lazy model loading and in-process caching.
- No automatic package installation or environment modifications.

## Requirements
ComfyUI and compatible versions of `torch`, `transformers` (with MusicGen support), `safetensors`, `sentencepiece`, and `accelerate`. This node does not install or upgrade packages.

## Install
1. Close ComfyUI.
2. Clone this repository into `ComfyUI/custom_nodes`:
   ```powershell
   cd "PATH_TO_COMFYUI\custom_nodes"
   git clone https://github.com/AngmarX-dev/ComfyUI-MusicGen.git
   ```
3. Place the existing model files in `ComfyUI/models/musicgen-small-local/`:
   ```text
   model.safetensors
   config.json
   generation_config.json
   preprocessor_config.json
   special_tokens_map.json
   spiece.model
   tokenizer.json
   tokenizer_config.json
   ```
4. Start ComfyUI and search for **MusicGen Small (Local) - Text to Audio** under **audio/musicgen**.

Set `COMFYUI_MUSICGEN_MODEL_DIR` to override the default model directory.

## First test
- Prompt: `Soft ambient instrumental music with gentle piano`
- Duration: 3 seconds
- Seed: 12345
- Device: AUTO
- Guidance scale: 3.0

Connect the `AUDIO` output to a ComfyUI audio preview or save node.

## GPU memory
MusicGen can require significant memory. A GPU with 6 GB VRAM may run out of memory depending on background GPU use and generation settings. Start with 2–3 seconds. If CUDA runs out of memory, select CPU; CPU generation is slower. Restart ComfyUI if CUDA memory remains occupied after a failed generation.

## License
The source code is MIT licensed. The MusicGen Small model has a separate **CC-BY-NC-4.0** license. Review the upstream model card and its terms, especially before commercial use.
