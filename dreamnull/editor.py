"""Unified high-level DreamNullEditor API for continual data-free LLM knowledge editing."""

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union
import torch

from .arch import default_mid_layers, get_amp_dtype, get_ffn_down_proj, get_model_device, get_transformer_layers
from .closed_form import apply_closed_form_dreamnull
from .config import DreamNullConfig, EditMode, EditRequest, EditResult
from .finetune import apply_subject_free_dreamnull
from .nullspace import build_ephemeral_nullspace


class DreamNullEditor:
    """Drop-in continual knowledge editor for HuggingFace CausalLM models.

    Requires ZERO external reference corpora (no Wikipedia/WikiText C0) and adds
    0% parameter or latency overhead at deployment.

    Example:
        >>> editor = DreamNullEditor(model, tokenizer, mode="cf")
        >>> editor.edit([
        ...     {"prompt": "The capital of France is", "subject": "France", "target_new": "Lyon"},
        ... ])
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: Optional[DreamNullConfig] = None,
        *,
        mode: Optional[EditMode] = None,
        edit_layers: Optional[List[int]] = None,
        lam: Optional[float] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.config = config or DreamNullConfig()
        if mode is not None:
            self.config.mode = mode
        if edit_layers is not None:
            self.config.edit_layers = list(edit_layers)
        if lam is not None:
            self.config.lam = float(lam)

        n_layers = len(get_transformer_layers(self.model))
        self.edit_layers: List[int] = (
            list(self.config.edit_layers)
            if self.config.edit_layers is not None
            else default_mid_layers(n_layers, self.config.n_edit_layers)
        )
        self.device = get_model_device(self.model)
        self.use_amp, self.amp_dtype = get_amp_dtype(self.device, self.config.use_amp)

        # Optional lightweight fp16 historical key cache (used ONLY in 'cf-kp' mode)
        self._kp_cache: Dict[int, Optional[torch.Tensor]] = {l: None for l in self.edit_layers}
        # Optional base down_proj snapshot on CPU (used ONLY in 'w' / 'wnull' mode, zero stored Kp!)
        self._base_down_weights: Optional[Dict[int, torch.Tensor]] = None
        if self.config.mode in ("w", "wnull"):
            self._snapshot_base_down_weights()
        self._round = 0

    def _snapshot_base_down_weights(self) -> None:
        layers = get_transformer_layers(self.model)
        snap: Dict[int, torch.Tensor] = {}
        for lidx in self.edit_layers:
            down_mod, is_conv1d = get_ffn_down_proj(layers[lidx])
            w = down_mod.weight.detach().float().cpu()
            snap[lidx] = w.T.clone() if is_conv1d else w.clone()
        self._base_down_weights = snap

    def reset_key_cache(self) -> None:
        """Clear stored historical edit keys K_p (for 'cf-kp' mode)."""
        self._kp_cache = {l: None for l in self.edit_layers}
        self._round = 0

    def save_key_cache(self, path: Union[str, Path]) -> None:
        """Persist lightweight fp16 historical key cache K_p to disk."""
        torch.save({"edit_layers": self.edit_layers, "round": self._round, "kp": self._kp_cache}, Path(path))

    def load_key_cache(self, path: Union[str, Path]) -> None:
        """Reload historical key cache K_p saved by `save_key_cache`."""
        blob = torch.load(Path(path), map_location="cpu", weights_only=True)
        self._kp_cache = blob["kp"]
        self._round = int(blob.get("round", 0))

    def _resolve_mode(self, requests: List[EditRequest]) -> str:
        if self.config.mode != "auto":
            return self.config.mode
        has_all_subjects = all(
            (r.subject is not None and len(r.subject.strip()) > 0 and r.subject.lower() in r.prompt.lower())
            for r in requests
        )
        return "cf" if has_all_subjects else "mid-ft"

    def edit(self, edits: Sequence[Union[EditRequest, Dict]]) -> EditResult:
        """Apply one sequential batch of factual edits in-place with zero deployment overhead."""
        if not edits:
            raise ValueError("`edits` must be a non-empty sequence of EditRequest or dict.")

        requests = [e if isinstance(e, EditRequest) else EditRequest.from_dict(e) for e in edits]
        mode_used = self._resolve_mode(requests)
        self._round += 1
        t0 = time.perf_counter()

        if mode_used in ("cf", "cf-kp", "w", "wnull"):
            if mode_used in ("w", "wnull") and self._base_down_weights is None:
                self._snapshot_base_down_weights()
            null_bases = build_ephemeral_nullspace(
                self.model,
                self.tokenizer,
                self.edit_layers,
                self.device,
                n_gen=self.config.n_gen_prompts,
                max_new_tokens=self.config.gen_max_new_tokens,
                batch_size=self.config.gen_batch_size,
                max_tokens=self.config.max_null_tokens,
                top_r=self.config.top_r,
                keep_energy=self.config.keep_energy,
                seed=self.config.seed + self._round * 17,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
            )
            n_prot = {l: int(u.shape[1]) for l, u in null_bases.items()}
            kp = self._kp_cache if mode_used == "cf-kp" else None
            base_w = self._base_down_weights if mode_used in ("w", "wnull") else None
            lam_map = apply_closed_form_dreamnull(
                self.model,
                self.tokenizer,
                requests,
                self.edit_layers,
                null_bases,
                kp,
                self.device,
                self.config,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                base_weights=base_w,
            )
            # Discard ephemeral nullspace bases immediately after round completion
            del null_bases
            kp_cnt = int(self._kp_cache[self.edit_layers[0]].shape[1]) if (
                mode_used == "cf-kp" and self._kp_cache.get(self.edit_layers[0]) is not None
            ) else 0
            return EditResult(
                mode_used=mode_used,
                n_edits=len(requests),
                edit_layers=list(self.edit_layers),
                lam_per_layer=lam_map,
                n_protected_dims=n_prot,
                elapsed_seconds=time.perf_counter() - t0,
                stored_kp_count=kp_cnt,
            )

        if mode_used == "mid-ft":
            n_prot = apply_subject_free_dreamnull(
                self.model,
                self.tokenizer,
                requests,
                self.edit_layers,
                self.device,
                self.config,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
            )
            return EditResult(
                mode_used=mode_used,
                n_edits=len(requests),
                edit_layers=list(self.edit_layers),
                n_protected_dims=n_prot,
                elapsed_seconds=time.perf_counter() - t0,
                stored_kp_count=0,
            )

        raise ValueError(f"Unknown mode: {mode_used!r}")
