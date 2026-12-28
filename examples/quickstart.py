"""Minimal 25-line quickstart for the DreamNull continual knowledge editing library."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from dreamnull import DreamNullConfig, DreamNullEditor


def main():
    model_id = "HuggingFaceTB/SmolLM2-135M"
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)

    # Mode options:
    #   "cf"     -> strictly stateless, zero external C0, zero stored Kp
    #   "cf-kp"  -> zero external C0 + lightweight fp16 prior keys Kp (best for 100-500+ edits)
    #   "mid-ft" -> subject-free continual mid-layer fine-tuning (no subject span needed)
    #   "auto"   -> uses "cf" when subjects are provided, else "mid-ft"
    editor = DreamNullEditor(model, tokenizer, config=DreamNullConfig(mode="cf-kp"))

    res = editor.edit([
        {"prompt": "The capital of France is", "subject": "France", "target_new": "Lyon"},
        {"prompt": "The mother tongue of Danielle Darrieux is", "subject": "Danielle Darrieux", "target_new": "English"},
    ])
    print("Edit complete:", res)

    # Verify updated prediction with 0% parameter/latency overhead
    inp = tokenizer("The capital of France is", return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=6, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    print("Post-edit output:", tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
