#!/usr/bin/env python3
"""Compare infer-runtime C++ LlamaModel + BpeTokenizer against Hugging Face Transformers."""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PUBLIC_DOMAIN_TEXT = (
    "Four score and seven years ago our fathers brought forth on this continent, "
    "a new nation, conceived in Liberty, and dedicated to the proposition that all men "
    "are created equal. Now we are engaged in a great civil war, testing whether that "
    "nation, or any nation so conceived and so dedicated, can long endure. We are met "
    "on a great battle-field of that war. We have come to dedicate a portion of that "
    "field, as a final resting place for those who here gave their lives that that "
    "nation might live. It is altogether fitting and proper that we should do this. "
    "But, in a larger sense, we can not dedicate, we can not consecrate, we can not "
    "hallow this ground. The brave men, living and dead, who struggled here, have "
    "consecrated it, far above our poor power to add or detract."
)


def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/SmolLM2-135M"
    bin_path = sys.argv[2] if len(sys.argv) > 2 else "./build-release/bench_real_model"
    quant = sys.argv[3] if len(sys.argv) > 3 else "f32"

    tok = AutoTokenizer.from_pretrained(model_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    hf_model.eval()

    with tempfile.TemporaryDirectory() as td:
        logits_path = Path(td) / "cpp_logits.bin"
        ppl_path = Path(td) / "ppl.txt"
        ppl_path.write_text(PUBLIC_DOMAIN_TEXT, encoding="utf-8")

        cmd = [
            bin_path,
            "--model-dir", model_dir,
            "--mode", "verify",
            "--quant", quant,
            "--threads", "4",
            "--max-new-tokens", "24",
            "--logits-out", str(logits_path),
            "--ppl-file", str(ppl_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        cpp = json.loads(proc.stdout)
        vocab = cpp["vocab_size"]
        cpp_logits = np.fromfile(logits_path, dtype=np.float32).reshape(len(cpp["prompts"]), vocab)

    print(f"=== Reference Verification ({quant}) | load_ms={cpp['load_ms']} ===")
    tok_exact_all = True
    greedy_exact_all = True
    max_abs_overall = 0.0
    cos_min = 1.0

    for idx, entry in enumerate(cpp["prompts"]):
        p = entry["prompt"]
        hf_ids = tok.encode(p, add_special_tokens=False)
        cpp_ids = entry["ids"]
        tok_match = (hf_ids == cpp_ids)
        tok_exact_all = tok_exact_all and tok_match

        with torch.no_grad():
            inp = torch.tensor([hf_ids], dtype=torch.long)
            hf_out = hf_model(inp).logits[0, -1].numpy()
            hf_gen = hf_model.generate(inp, max_new_tokens=24, do_sample=False)[0, len(hf_ids):].tolist()

        diff = np.abs(cpp_logits[idx] - hf_out)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        cos = float(np.dot(cpp_logits[idx], hf_out) / (np.linalg.norm(cpp_logits[idx]) * np.linalg.norm(hf_out)))
        max_abs_overall = max(max_abs_overall, max_abs)
        cos_min = min(cos_min, cos)

        cpp_gen = entry["gen_ids"]
        gen_match = (cpp_gen == hf_gen)
        greedy_exact_all = greedy_exact_all and gen_match
        matched_prefix = 0
        for a, b in zip(cpp_gen, hf_gen):
            if a == b:
                matched_prefix += 1
            else:
                break

        print(f"[Prompt {idx}] tok_match={tok_match} ({len(cpp_ids)}/{len(hf_ids)}) "
              f"max_abs_err={max_abs:.6f} mean_abs_err={mean_abs:.6f} cos={cos:.8f} "
              f"greedy_match={matched_prefix}/24")
        if not tok_match:
            print("  HF  IDs:", hf_ids)
            print("  C++ IDs:", cpp_ids)
        print(f"  C++ output: {entry['gen_text']!r}")
        if not gen_match:
            print(f"  HF  output: {tok.decode(hf_gen)!r}")

    # HF perplexity on same passage
    ppl_ids = tok.encode(PUBLIC_DOMAIN_TEXT, add_special_tokens=False)[:256]
    with torch.no_grad():
        inp = torch.tensor([ppl_ids], dtype=torch.long)
        logits = hf_model(inp).logits[0, :-1]
        targets = inp[0, 1:]
        hf_nll = float(torch.nn.functional.cross_entropy(logits, targets).item())
        hf_ppl = math.exp(hf_nll)

    print(f"[Perplexity] tokens={len(ppl_ids)} | HF nll={hf_nll:.6f} ppl={hf_ppl:.4f} | "
          f"C++ nll={cpp['avg_nll']:.6f} ppl={cpp['perplexity']:.4f} | "
          f"ppl_diff={abs(hf_ppl - cpp['perplexity']):.6f}")
    print(f"[Summary] quant={quant} tok_exact={tok_exact_all} greedy_exact={greedy_exact_all} "
          f"max_abs_err={max_abs_overall:.6f} min_cos={cos_min:.8f}")


if __name__ == "__main__":
    main()
