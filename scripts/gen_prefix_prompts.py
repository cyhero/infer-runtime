#!/usr/bin/env python3
"""Generate newline-delimited /v1/completions request bodies for prefix-cache sweeps.

The server's deterministic tokenizer maps each whitespace-separated word to
FNV-1a(word) % vocab_size (vocab_size = 128). This script picks one word per
token id, so every generated prompt has an exactly known token sequence and
prefix sharing can be controlled at KV-block granularity (block = 16 tokens).

Prompt layout (all prompts have the same length, a multiple of 16 tokens):
  * a request is a "shared" request with probability hit/100: its first
    SHARED_BLOCKS blocks are a fixed shared system prefix, the remaining
    blocks are unique to that request;
  * otherwise every block is unique to that request.
Each line is one JSON body with "stream": true.
"""
import argparse
import json
import sys

VOCAB = 128
BLOCK = 16


def token_words():
    words = {}
    i = 0
    while len(words) < VOCAB:
        w = "w%d" % i
        h = 2166136261
        for c in w.encode():
            h ^= c
            h = (h * 16777619) & 0xFFFFFFFF
        words.setdefault(h % VOCAB, w)
        i += 1
    return [words[t] for t in range(VOCAB)]


class Rng:
    """Small deterministic xorshift64* generator (reproducible across Python versions)."""

    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFFFFFFFFFF or 0x9E3779B97F4A7C15

    def next(self):
        x = self.s
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        self.s = x
        return (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF

    def below(self, n):
        return self.next() % n


def unique_block(rng):
    # Random tokens; the chance that two independent 16-token blocks collide is 128^-16.
    return [rng.below(VOCAB) for _ in range(BLOCK)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hit", type=int, required=True, help="target share of requests using the shared prefix (percent)")
    ap.add_argument("--count", type=int, default=20000, help="number of request bodies")
    ap.add_argument("--prompt-blocks", type=int, default=8, help="prompt length in KV blocks (16 tokens each)")
    ap.add_argument("--shared-blocks", type=int, default=8, help="shared prefix length in KV blocks")
    ap.add_argument("--max-tokens", type=int, default=32, help="generated tokens per request")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="-")
    a = ap.parse_args()
    if not (0 <= a.hit <= 100):
        sys.exit("--hit must be within 0..100")
    if not (1 <= a.shared_blocks <= a.prompt_blocks):
        sys.exit("need 1 <= --shared-blocks <= --prompt-blocks")

    words = token_words()
    rng = Rng(a.seed)
    shared = []
    for _ in range(a.shared_blocks):
        shared += unique_block(rng)
    # Distinct seed stream for unique content so the shared prefix never depends on --hit.
    urng = Rng(a.seed ^ 0xA5A5A5A5)

    out = sys.stdout if a.out == "-" else open(a.out, "w")
    try:
        for i in range(a.count):
            use_shared = (i % 100) < a.hit
            toks = []
            for b in range(a.prompt_blocks):
                if use_shared and b < a.shared_blocks:
                    toks += shared[b * BLOCK:(b + 1) * BLOCK]
                else:
                    toks += unique_block(urng)
            prompt = " ".join(words[t] for t in toks)
            out.write(json.dumps({"prompt": prompt, "max_tokens": a.max_tokens, "stream": True},
                                 separators=(",", ":")) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
