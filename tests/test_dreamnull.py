"""Self-contained unit and integration tests for the `dreamnull` library.
Runs in seconds on CPU with zero external downloads.
"""

import tempfile
from pathlib import Path
import unittest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from dreamnull import DreamNullConfig, DreamNullEditor, EditRequest
from dreamnull.closed_form import push_through_update
from dreamnull.nullspace import calibrate_lambda, dual_gram_top_basis


class TinyTokenizer:
    """Minimal HuggingFace-compatible tokenizer for fast offline integration tests."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = True):
        # Deterministic word-level hash into [10, vocab_size - 1]
        toks = [10 + (sum(ord(c) * (i + 1) for i, c in enumerate(w)) % (self.vocab_size - 12)) for w in text.strip().split()]
        if not toks:
            toks = [10]
        return ([self.bos_token_id] + toks) if add_special_tokens else toks

    def __call__(self, texts, return_tensors="pt", padding=True):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode(t, add_special_tokens=True) for t in texts]
        ml = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), ml), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), ml), dtype=torch.long)
        for i, s in enumerate(seqs):
            if self.padding_side == "left":
                ids[i, ml - len(s) :] = torch.tensor(s, dtype=torch.long)
                mask[i, ml - len(s) :] = 1
            else:
                ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class TestDreamNullMath(unittest.TestCase):
    def test_dual_gram_orthonormality_and_projection(self):
        torch.manual_seed(0)
        Z = torch.randn(48, 128)
        U = dual_gram_top_basis(Z, keep_energy=0.75, top_r=64)
        r = U.shape[1]
        self.assertGreater(r, 0)
        self.assertLessEqual(r, 48)
        eye = torch.eye(r)
        self.assertLess((U.T @ U - eye).abs().max().item(), 1e-5)

        # Projection P = I - U U^T must annihilate U and be idempotent
        P = torch.eye(128) - U @ U.T
        self.assertLess((P @ U).abs().max().item(), 1e-5)
        self.assertLess((P @ P - P).abs().max().item(), 1e-5)

    def test_push_through_matches_dense_inversion_exactly(self):
        torch.manual_seed(7)
        d_model, d_ff, m, B = 32, 96, 12, 4
        R_l = torch.randn(d_model, B)
        K_all = torch.randn(d_ff, m)
        U = dual_gram_top_basis(torch.randn(24, d_ff), keep_energy=0.60, top_r=20)
        lam = 2.5

        # Fast O(m^3) push-through solver
        dW_fast = push_through_update(R_l, K_all, U, n_current=B, lam=lam)

        # Naive dense O(d_ff^3) AlphaEdit formula: R_l K_1^T P (K_all K_all^T P + lam I)^{-1}
        P = torch.eye(d_ff) - U @ U.T
        K_1 = K_all[:, -B:]
        dense_mat = K_all @ K_all.T @ P + lam * torch.eye(d_ff)
        dW_dense = R_l @ K_1.T @ P @ torch.linalg.inv(dense_mat)

        max_err = (dW_fast - dW_dense).abs().max().item()
        self.assertLess(max_err, 1e-4, f"Push-through diverged from dense solve: max_err={max_err}")

    def test_auto_lambda_scale_invariance(self):
        torch.manual_seed(3)
        K = torch.randn(64, 10)
        U = dual_gram_top_basis(torch.randn(20, 64), keep_energy=0.5, top_r=16)
        PK = K - U @ (U.T @ K)

        lam_1 = calibrate_lambda(K, PK, fixed_lam=None, auto_ratio=0.65)
        lam_10 = calibrate_lambda(10.0 * K, 10.0 * PK, fixed_lam=None, auto_ratio=0.65)
        # Scaling K by 10x scales ||k||^2 by 100x -> auto-lambda scales by exact 100x
        self.assertAlmostEqual(lam_10 / lam_1, 100.0, places=3)


class TestDreamNullEditorEndToEnd(unittest.TestCase):
    def _make_mini_llama(self):
        torch.manual_seed(42)
        cfg = LlamaConfig(
            vocab_size=256,
            hidden_size=48,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=128,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        return LlamaForCausalLM(cfg).eval()

    def _target_logprob(self, model, tok, prompt: str, target_new: str) -> float:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        t_id = tok.encode(target_new, add_special_tokens=False)[0]
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([p_ids])).logits[0, -1]
            lp = torch.log_softmax(lg, dim=-1)[t_id].item()
        return lp

    def test_cf_kp_and_key_cache_roundtrip(self):
        model = self._make_mini_llama()
        tok = TinyTokenizer(256)
        orig_params = sum(p.numel() for p in model.parameters())

        cfg = DreamNullConfig(
            mode="cf-kp",
            edit_layers=[1, 2, 3],
            n_gen_prompts=8,
            gen_max_new_tokens=8,
            max_null_tokens=64,
            top_r=16,
            keep_energy=0.50,
            v_steps=35,
            v_lr=0.5,
            clamp_norm_factor=3.0,
            auto_lam_ratio=0.1,
            use_amp=False,
        )
        editor = DreamNullEditor(model, tok, config=cfg)
        prompt = "The capital of Wonderland"
        target = "Zirconia"
        lp_before = self._target_logprob(model, tok, prompt, target)

        res1 = editor.edit([{"prompt": prompt, "subject": "Wonderland", "target_new": target}])
        lp_after = self._target_logprob(model, tok, prompt, target)

        self.assertEqual(res1.mode_used, "cf-kp")
        self.assertEqual(res1.stored_kp_count, 1)
        self.assertEqual(sum(p.numel() for p in model.parameters()), orig_params)
        self.assertGreater(lp_after, lp_before + 0.5)

        # Save & reload Kp cache and apply a second sequential round
        with tempfile.TemporaryDirectory() as td:
            kp_path = Path(td) / "kp_cache.pt"
            editor.save_key_cache(kp_path)
            editor.reset_key_cache()
            editor.load_key_cache(kp_path)
            res2 = editor.edit([EditRequest("The founder of Acme is", "Alice", subject="Acme")])
            self.assertEqual(res2.stored_kp_count, 2)

    def test_auto_mode_switches_to_mid_ft_when_subject_omitted(self):
        model = self._make_mini_llama()
        tok = TinyTokenizer(256)
        orig_params = sum(p.numel() for p in model.parameters())

        cfg = DreamNullConfig(
            mode="auto",
            edit_layers=[1, 2, 3],
            ft_steps=15,
            ft_lr=5e-3,
            ft_batch_size=2,
            ft_probe_batch_size=2,
            ft_distill_weight=0.2,
            use_amp=False,
        )
        editor = DreamNullEditor(model, tok, config=cfg)
        prompt = "Who invented the quantum toaster?"
        target = "Bob"
        lp_before = self._target_logprob(model, tok, prompt, target)

        res = editor.edit([{"prompt": prompt, "target_new": target}])
        lp_after = self._target_logprob(model, tok, prompt, target)

        self.assertEqual(res.mode_used, "mid-ft")
        self.assertEqual(sum(p.numel() for p in model.parameters()), orig_params)
        self.assertGreater(lp_after, lp_before)

    def test_wnull_zero_kp_sequential_rounds(self):
        model = self._make_mini_llama()
        tok = TinyTokenizer(256)
        orig_params = sum(p.numel() for p in model.parameters())

        cfg = DreamNullConfig(
            mode="wnull",
            edit_layers=[1, 2, 3],
            n_gen_prompts=8,
            gen_max_new_tokens=8,
            max_null_tokens=64,
            top_r=16,
            keep_energy=0.50,
            v_steps=30,
            v_lr=0.5,
            clamp_norm_factor=3.0,
            auto_lam_ratio=0.1,
            use_amp=False,
        )
        editor = DreamNullEditor(model, tok, config=cfg)
        p1, t1 = "The capital of Wonderland", "Zirconia"
        lp1_before = self._target_logprob(model, tok, p1, t1)
        r1 = editor.edit([{"prompt": p1, "subject": "Wonderland", "target_new": t1}])
        r2 = editor.edit([{"prompt": "The founder of Acme", "subject": "Acme", "target_new": "Alice"}])
        lp1_after = self._target_logprob(model, tok, p1, t1)

        self.assertEqual(r1.mode_used, "wnull")
        self.assertEqual(r2.stored_kp_count, 0)
        self.assertEqual(sum(p.numel() for p in model.parameters()), orig_params)
        self.assertGreater(lp1_after, lp1_before + 0.3)


if __name__ == "__main__":
    unittest.main()
