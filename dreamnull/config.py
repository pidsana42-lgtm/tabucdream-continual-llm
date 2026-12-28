"""Configuration and structured request/result dataclasses for DreamNull."""

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional


EditMode = Literal["auto", "cf", "cf-kp", "w", "wnull", "mid-ft"]


@dataclass
class EditRequest:
    """Single factual edit request.

    For closed-form modes ('cf', 'cf-kp'), provide `subject` (which must appear in `prompt`).
    For subject-free fine-tuning ('mid-ft'), `subject` can be omitted.
    """
    prompt: str
    target_new: str
    subject: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Dict) -> "EditRequest":
        return cls(
            prompt=str(d["prompt"]),
            target_new=str(d["target_new"]),
            subject=d.get("subject"),
        )


@dataclass
class DreamNullConfig:
    """Hyperparameters for DreamNullEditor.

    Setting `lam=None` enables automatic scale-matched regularization
    (`lam = auto_lam_ratio * median(||P k_1||^2)`), which adapts seamlessly across
    architectures (e.g. Llama-3 vs Qwen2.5 vs SmolLM2) without manual tuning.
    """
    mode: EditMode = "auto"
    edit_layers: Optional[List[int]] = None
    n_edit_layers: int = 5

    # Ephemeral self-generated nullspace (Dual-Gram SVD)
    n_gen_prompts: int = 96
    gen_max_new_tokens: int = 24
    gen_batch_size: int = 32
    max_null_tokens: int = 2048
    top_r: int = 768
    keep_energy: float = 0.75

    # Closed-form step-1 (target residual optimization) & step-2 (push-through solve)
    v_steps: int = 20
    v_lr: float = 0.25
    v_kl_factor: float = 0.0625
    v_weight_decay: float = 0.05
    clamp_norm_factor: float = 0.75
    lam: Optional[float] = None
    auto_lam_ratio: float = 0.65
    wnull_energy: float = 0.95
    wnull_max_rank: int = 1024

    # Subject-free continual fine-tuning ('mid-ft')
    ft_steps: int = 35
    ft_lr: float = 4e-5
    ft_batch_size: int = 8
    ft_probe_batch_size: int = 4
    ft_keep_energy: float = 0.62
    ft_max_rank: int = 256
    ft_distill_weight: float = 1.5
    ft_anchor_weight: float = 0.05
    ft_topk: int = 256
    ft_min_dream_len: int = 5
    ft_min_distinct_ratio: float = 0.60

    # Runtime
    use_amp: bool = True
    seed: int = 42


@dataclass
class EditResult:
    """Structured summary returned after each `DreamNullEditor.edit(...)` call."""
    mode_used: str
    n_edits: int
    edit_layers: List[int]
    lam_per_layer: Dict[int, float] = field(default_factory=dict)
    n_protected_dims: Dict[int, int] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    stored_kp_count: int = 0
