#!/usr/bin/env python3
"""
Benchmark comparison: PyTorch MPS vs MLX for WeDLM inference.

This script compares:
1. PyTorch with MPS backend (standard autoregressive generation)
2. MLX with mlx-lm (optimized for Apple Silicon)

Both use the WeDLM-8B-Instruct model.
"""

import argparse
import time
import sys
import os

# Test prompts designed to generate long responses
TEST_PROMPTS = [
    "Write a detailed essay explaining the history of artificial intelligence, from its origins in the 1950s to modern deep learning. Include key milestones, important researchers, and major breakthroughs.",
    "Explain the complete process of photosynthesis in plants, including the light-dependent reactions, the Calvin cycle, and how ATP and NADPH are produced and used. Describe the role of chlorophyll and other pigments.",
    "Write a comprehensive Python implementation of a binary search tree with insert, delete, search, and traversal methods. Include detailed comments explaining each operation and its time complexity.",
]

def benchmark_mlx(model_path: str, prompts: list, max_tokens: int = 128, warmup: int = 1):
    """Benchmark MLX inference."""
    print("\n" + "="*60)
    print("MLX Benchmark")
    print("="*60)

    from mlx_lm import load, generate

    print(f"Loading model from {model_path}...")
    model, tokenizer = load(model_path)
    print("Model loaded.")

    results = []

    for i, prompt in enumerate(prompts):
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # Warmup
        for _ in range(warmup):
            _ = generate(model, tokenizer, prompt=formatted, max_tokens=16, verbose=False)

        # Timed run
        start = time.perf_counter()
        response = generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, verbose=False)
        end = time.perf_counter()

        # Clean response
        response = response.split("<|im_end|>")[0].strip()

        # Count tokens
        output_tokens = len(tokenizer.encode(response))
        elapsed = end - start
        tok_per_sec = output_tokens / elapsed if elapsed > 0 else 0

        results.append({
            "prompt_idx": i,
            "output_tokens": output_tokens,
            "elapsed": elapsed,
            "tok_per_sec": tok_per_sec,
        })

        print(f"\nPrompt {i+1}: '{prompt[:50]}...'")
        print(f"  Output tokens: {output_tokens}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Throughput: {tok_per_sec:.1f} tok/s")

    avg_throughput = sum(r["tok_per_sec"] for r in results) / len(results)
    print(f"\n{'='*40}")
    print(f"MLX Average Throughput: {avg_throughput:.1f} tok/s")
    print(f"{'='*40}")

    return results, avg_throughput


def benchmark_pytorch_mps(model_path: str, prompts: list, max_tokens: int = 128, warmup: int = 1):
    """Benchmark PyTorch MPS inference."""
    print("\n" + "="*60)
    print("PyTorch MPS Benchmark")
    print("="*60)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        print("MPS not available, skipping PyTorch MPS benchmark")
        return None, 0

    device = torch.device("mps")
    print(f"Loading model from {model_path}...")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=torch.float16,
    )
    model = model.to(device)
    model.eval()
    print("Model loaded.")

    results = []

    for i, prompt in enumerate(prompts):
        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]

        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                _ = model.generate(
                    **inputs,
                    max_new_tokens=16,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

        # Sync before timing
        torch.mps.synchronize()

        # Timed run
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.mps.synchronize()
        end = time.perf_counter()

        output_tokens = outputs.shape[1] - input_len
        elapsed = end - start
        tok_per_sec = output_tokens / elapsed if elapsed > 0 else 0

        response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

        results.append({
            "prompt_idx": i,
            "output_tokens": output_tokens,
            "elapsed": elapsed,
            "tok_per_sec": tok_per_sec,
        })

        print(f"\nPrompt {i+1}: '{prompt[:50]}...'")
        print(f"  Output tokens: {output_tokens}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Throughput: {tok_per_sec:.1f} tok/s")

    avg_throughput = sum(r["tok_per_sec"] for r in results) / len(results)
    print(f"\n{'='*40}")
    print(f"PyTorch MPS Average Throughput: {avg_throughput:.1f} tok/s")
    print(f"{'='*40}")

    return results, avg_throughput


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch MPS vs MLX")
    parser.add_argument("--mlx-model", type=str, default="./wedlm-8b-mlx-4bit",
                        help="Path to MLX model")
    parser.add_argument("--pytorch-model", type=str, default="./wedlm-8b-original",
                        help="Path to PyTorch model (HuggingFace format)")
    parser.add_argument("--max-tokens", type=int, default=128,
                        help="Maximum tokens to generate")
    parser.add_argument("--warmup", type=int, default=1,
                        help="Number of warmup runs")
    parser.add_argument("--mlx-only", action="store_true",
                        help="Only run MLX benchmark")
    parser.add_argument("--pytorch-only", action="store_true",
                        help="Only run PyTorch benchmark")
    args = parser.parse_args()

    print("="*60)
    print("WeDLM Inference Benchmark: PyTorch MPS vs MLX")
    print("="*60)
    print(f"Max tokens: {args.max_tokens}")
    print(f"Warmup runs: {args.warmup}")
    print(f"Test prompts: {len(TEST_PROMPTS)}")

    mlx_avg = 0
    pytorch_avg = 0

    if not args.pytorch_only:
        if os.path.exists(args.mlx_model):
            _, mlx_avg = benchmark_mlx(args.mlx_model, TEST_PROMPTS, args.max_tokens, args.warmup)
        else:
            print(f"\nMLX model not found at {args.mlx_model}")

    if not args.mlx_only:
        if os.path.exists(args.pytorch_model):
            _, pytorch_avg = benchmark_pytorch_mps(args.pytorch_model, TEST_PROMPTS, args.max_tokens, args.warmup)
        else:
            print(f"\nPyTorch model not found at {args.pytorch_model}")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    if mlx_avg > 0:
        print(f"MLX (4-bit):      {mlx_avg:.1f} tok/s")
    if pytorch_avg > 0:
        print(f"PyTorch MPS:      {pytorch_avg:.1f} tok/s")

    if mlx_avg > 0 and pytorch_avg > 0:
        speedup = mlx_avg / pytorch_avg
        print(f"\nMLX Speedup:      {speedup:.2f}x")

    print("="*60)


if __name__ == "__main__":
    main()
