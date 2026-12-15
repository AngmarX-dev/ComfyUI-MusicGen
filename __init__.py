"""ComfyUI-MusicGen: local Transformers MusicGen Small node."""
from __future__ import annotations
import os
import threading
from typing import Any
import torch

try:
    import folder_paths
    _MODELS_DIR = folder_paths.models_dir
except Exception:
    _MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))

MODEL_DIR = os.environ.get("COMFYUI_MUSICGEN_MODEL_DIR", os.path.join(_MODELS_DIR, "musicgen-small-local"))
_LOCK = threading.RLock()
_CACHE: dict[str, tuple[Any, Any, torch.device]] = {}


def _device(choice: str) -> torch.device:
    choice = choice.upper()
    if choice == "CPU":
        return torch.device("cpu")
    if choice == "CUDA":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA selected, but PyTorch cannot access CUDA.")
        return torch.device("cuda")
    if choice == "AUTO":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown device: {choice}")


def _load(choice: str):
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    model_dir = os.path.abspath(os.path.expanduser(MODEL_DIR))
    weights = os.path.join(model_dir, "model.safetensors")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"MusicGen model folder not found: {model_dir}")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"Missing local weights: {weights}")

    dev = _device(choice)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    key = f"{model_dir}|{dev.type}|{dtype}"
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        print(f"[ComfyUI-MusicGen] Loading {model_dir} on {dev} ({dtype})")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        model = MusicgenForConditionalGeneration.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model.eval()
        model.to(dev)
        _CACHE[key] = (processor, model, dev)
        print("[ComfyUI-MusicGen] Model ready.")
        return _CACHE[key]


class MusicGenLocalTextToAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": "Soft ambient instrumental music with gentle piano"}),
            "duration_seconds": ("INT", {"default": 3, "min": 1, "max": 20, "step": 1}),
            "seed": ("INT", {"default": 12345, "min": 0, "max": 2147483647}),
            "device": (["AUTO", "CUDA", "CPU"], {"default": "AUTO"}),
            "guidance_scale": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/musicgen"

    def generate(self, prompt, duration_seconds, seed, device, guidance_scale):
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("Enter a text prompt describing the music.")
        duration_seconds = int(duration_seconds)
        if not 1 <= duration_seconds <= 20:
            raise ValueError("Duration must be between 1 and 20 seconds.")

        processor, model, dev = _load(device)
        tokens = duration_seconds * 50
        actual_seed = int(seed)
        if actual_seed == 0:
            actual_seed = int(torch.randint(1, 2147483647, (1,)).item())

        batch = processor(text=[prompt], padding=True, return_tensors="pt")
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in batch.items()}
        print(f"[ComfyUI-MusicGen] Generating {duration_seconds}s, seed={actual_seed}")

        cuda_devices = [dev.index or torch.cuda.current_device()] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(actual_seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(actual_seed)
            with torch.inference_mode():
                result = model.generate(
                    **inputs,
                    do_sample=True,
                    guidance_scale=float(guidance_scale),
                    max_new_tokens=tokens,
                )

        audio = result.audio_values if hasattr(result, "audio_values") else result
        if isinstance(audio, dict):
            audio = audio.get("audio_values")
        if not torch.is_tensor(audio):
            raise RuntimeError("MusicGen returned an unexpected audio output.")

        audio = audio.detach().to(device="cpu", dtype=torch.float32)
        if audio.ndim == 1:
            audio = audio.unsqueeze(0).unsqueeze(0)
        elif audio.ndim == 2:
            audio = audio.unsqueeze(1)
        elif audio.ndim == 3 and audio.shape[-1] <= 2 and audio.shape[1] > 2:
            audio = audio.transpose(1, 2)
        elif audio.ndim != 3:
            raise RuntimeError(f"Unsupported audio shape: {tuple(audio.shape)}")

        audio_cfg = getattr(getattr(model.config, "audio_encoder", None), "sampling_rate", 32000)
        return ({"waveform": audio.contiguous(), "sample_rate": int(audio_cfg or 32000)},)


NODE_CLASS_MAPPINGS = {"MusicGenLocalTextToAudio": MusicGenLocalTextToAudio}
NODE_DISPLAY_NAME_MAPPINGS = {"MusicGenLocalTextToAudio": "MusicGen Small (Local) - Text to Audio"}
