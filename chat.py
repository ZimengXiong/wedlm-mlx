#!/usr/bin/env python3
"""Simple chat interface for WeDLM."""

import argparse
import time
from wedlm_mlx import load
from mlx_lm import stream_generate

MODELS = {
    "4bit": "./wedlm-8b-mlx-4bit",
    "8bit": "./wedlm-8b-mlx-8bit",
    "fp16": "./wedlm-8b-mlx-fp16",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["4bit", "8bit", "fp16"], default="4bit")
    args = parser.parse_args()

    path = MODELS[args.model]
    print(f"Loading WeDLM-8B ({args.model})...")
    model, tokenizer = load(path)
    print("Ready!\n")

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
        token_count = 0
        ttft = None
        start_time = time.perf_counter()

        for chunk in stream_generate(model, tokenizer, prompt=prompt, max_tokens=512):
            if ttft is None:
                ttft = (time.perf_counter() - start_time) * 1000  # ms

            text = chunk.text
            if "<|im_end|>" in text:
                text = text.split("<|im_end|>")[0]
                response_parts.append(text)
                print(text, end="", flush=True)
                token_count += 1
                break

            response_parts.append(text)
            print(text, end="", flush=True)
            token_count += 1

        end_time = time.perf_counter()
        total_time = end_time - start_time
        tok_per_sec = token_count / total_time if total_time > 0 else 0

        response = "".join(response_parts).strip()
        history.append({"role": "assistant", "content": response})

        print(f"\n\n[TTFT: {ttft:.1f}ms | {tok_per_sec:.1f} tok/s | {token_count} tokens]\n")

if __name__ == "__main__":
    main()
