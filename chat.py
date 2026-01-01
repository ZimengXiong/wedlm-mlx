#!/usr/bin/env python3
"""Simple chat interface for WeDLM with diffusion-style decoding."""

import argparse
from wedlm_mlx import load, wedlm_generate

MODELS = {
    "4bit": "./wedlm-8b-mlx-4bit",
    "8bit": "./wedlm-8b-mlx-8bit",
    "fp16": "./wedlm-8b-mlx-fp16",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["4bit", "8bit", "fp16"], default="8bit")
    parser.add_argument("--window-size", type=int, default=16, help="WeDLM window size")
    parser.add_argument("--entropy-threshold", type=float, default=0.6, help="Entropy threshold (paper default: 0.6)")
    parser.add_argument("--min-tokens", type=int, default=1, help="Min tokens per step")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0=greedy)")
    parser.add_argument("--fast", action="store_true", help="Use fast preset (threshold=2.0)")
    parser.add_argument("--max-speed", action="store_true", help="Use max speed preset (threshold=3.0, min=4)")
    parser.add_argument("--warmup", action="store_true", help="Warm up model before chat")
    args = parser.parse_args()

    # Speed presets
    if args.max_speed:
        args.window_size = 16
        args.entropy_threshold = 3.0
        args.min_tokens = 4
    elif args.fast:
        args.window_size = 16
        args.entropy_threshold = 2.0

    path = MODELS[args.model]
    print(f"Loading WeDLM-8B ({args.model})...")
    model, tokenizer = load(path)

    if args.warmup:
        print("Warming up model...", end="", flush=True)
        # Warm up with varying lengths to cover more compilation paths
        for length in [16, 64, 128, 256, 512]:
            dummy = "x " * (length // 2)
            warmup_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": dummy}],
                tokenize=False, add_generation_prompt=True
            )
            for _ in wedlm_generate(
                model, tokenizer, prompt=warmup_prompt, max_tokens=32,
                wedlm_window_size=args.window_size, entropy_threshold=args.entropy_threshold,
                min_tokens_per_step=args.min_tokens, temperature=args.temperature,
            ):
                pass
        print(" done!")

    print(f"Ready! (window={args.window_size}, threshold={args.entropy_threshold}, temp={args.temperature})\n")

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break
        if user_input.lower() == "clear":
            history = []
            print("History cleared.\n")
            continue

        history.append({"role": "user", "content": user_input})
        prompt = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)

        print("Assistant: ", end="", flush=True)

        response_parts = []
        result = None

        generator = wedlm_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=512,
            wedlm_window_size=args.window_size,
            entropy_threshold=args.entropy_threshold,
            min_tokens_per_step=args.min_tokens,
            temperature=args.temperature,
            stop_strings=["<|im_end|>"],
        )

        # Use while/try to capture the generator's return value
        try:
            while True:
                chunk = next(generator)
                response_parts.append(chunk)
                print(chunk, end="", flush=True)
        except StopIteration as e:
            result = e.value

        response = "".join(response_parts).strip()
        history.append({"role": "assistant", "content": response})

        if result:
            stats = result.stats
            total_ms = stats['prompt_time_ms'] + stats['decode_time_ms']
            print(f"\n\n[Prefill: {stats['prompt_time_ms']:.0f}ms ({stats['prompt_tokens']} tok @ {stats['prompt_tps']:.0f} tok/s) | "
                  f"Decode: {stats['generated_tokens']} tok in {stats['decode_steps']} steps ({stats['tokens_per_step']:.1f} tok/step) @ {stats['decode_tps']:.1f} tok/s | "
                  f"Total: {total_ms/1000:.1f}s]\n")
        else:
            print("\n")

if __name__ == "__main__":
    main()
