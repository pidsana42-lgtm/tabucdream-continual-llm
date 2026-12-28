"""Architecture-agnostic Transformer block and FFN projection discovery."""

from typing import List, Tuple
import torch
import torch.nn as nn


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer list across Llama, Qwen, Mistral, Gemma, SmolLM, GPT-2, GPT-NeoX, Phi."""
    candidates = [
        ("model", "layers"),       # Llama, Qwen2/2.5/3, Mistral, Gemma, SmolLM, Phi-3
        ("transformer", "h"),      # GPT-2, GPT-J, Falcon, Qwen1
        ("gpt_neox", "layers"),    # Pythia, GPT-NeoX
        ("model", "decoder", "layers"),  # OPT
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list)) and len(obj) > 0:
            return obj
    raise ValueError(
        f"Unsupported model architecture '{type(model).__name__}': "
        "could not locate decoder layer list."
    )


def get_ffn_down_proj(layer: nn.Module) -> Tuple[nn.Module, bool]:
    """Return `(down_proj_module, is_conv1d_transposed)` for a decoder layer.

    `is_conv1d_transposed=True` handles HuggingFace GPT-2 Conv1D layers whose weight
    shape is `(in_features, out_features)` instead of standard `nn.Linear`'s `(out, in)`.
    """
    # Llama / Qwen / Mistral / Gemma / SmolLM / Phi
    if hasattr(layer, "mlp"):
        mlp = layer.mlp
        for name in ("down_proj", "w2", "c_proj", "fc_out", "dense_4h_to_h"):
            if hasattr(mlp, name):
                mod = getattr(mlp, name)
                is_conv1d = type(mod).__name__ == "Conv1D"
                return mod, is_conv1d
    # OPT / Bart style
    if hasattr(layer, "fc2"):
        return layer.fc2, False
    raise ValueError(f"Could not locate FFN down-projection inside layer '{type(layer).__name__}'.")


def get_ffn_trainable_modules(layer: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return all linear FFN projections inside a layer for subject-free fine-tuning."""
    out = []
    if hasattr(layer, "mlp"):
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3", "c_fc", "c_proj", "gate_up_proj"):
            if hasattr(mlp, name):
                out.append((name, getattr(mlp, name)))
    elif hasattr(layer, "fc1") and hasattr(layer, "fc2"):
        out.extend([("fc1", layer.fc1), ("fc2", layer.fc2)])
    return out


def default_mid_layers(n_layers: int, n_edit: int = 5) -> List[int]:
    """Choose the standard mid-layer associative editing block (e.g. L4..L8 for 28–32L models)."""
    if n_layers <= n_edit:
        return list(range(n_layers))
    start = max(1, min(4, n_layers // 6)) if n_layers >= 12 else max(0, n_layers // 4)
    end = min(start + n_edit, n_layers - 1)
    return list(range(start, end))


def get_hidden_size(model: nn.Module) -> int:
    cfg = model.config
    for attr in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise ValueError("Could not determine model hidden size from model.config.")


def get_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def get_amp_dtype(device: torch.device, use_amp: bool) -> Tuple[bool, torch.dtype]:
    if not use_amp or device.type != "cuda":
        return False, torch.float32
    cc_major = torch.cuda.get_device_capability(device)[0]
    return True, (torch.bfloat16 if cc_major >= 8 else torch.float16)
