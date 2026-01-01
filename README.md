# WeDLM-MLX

MLX implementation of [WeDLM (Window-based Efficient Diffusion Language Model)](https://arxiv.org/abs/2512.22737) for Apple Silicon.

WeDLM introduces a novel approach to language model decoding that combines diffusion-style parallel generation with topological reordering for efficient inference.

## Features

- **Entropy-based parallel decoding**: Multiple tokens generated simultaneously based on prediction confidence
- **Topological reordering**: Non-mask tokens moved to physical prefix of KV cache while preserving logical positions via RoPE
- **Optimized for Apple Silicon**: Native MLX implementation with Metal acceleration
- **Multiple quantization options**: 4-bit, 8-bit, and fp16 variants

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for fast, reliable dependency management.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the repository
git clone https://github.com/zimengxiong/WeDLM-MLX.git
cd WeDLM-MLX

# Install dependencies (creates .venv automatically)
uv sync

# Activate environment
source .venv/bin/activate
```

**Note**: The `wedlm_mlx` package is included until the mlx-lm PR is merged. After that, it will use the official mlx-lm package.

## Models

| Model | HuggingFace | Size |
|-------|-------------|------|
| WeDLM-8B-Instruct-MLX-4bit | [zimengxiong/WeDLM-8B-Instruct-MLX-4bit](https://huggingface.co/zimengxiong/WeDLM-8B-Instruct-MLX-4bit) | ~4.3 GB |
| WeDLM-8B-Instruct-MLX-8bit | [zimengxiong/WeDLM-8B-Instruct-MLX-8bit](https://huggingface.co/zimengxiong/WeDLM-8B-Instruct-MLX-8bit) | ~8.1 GB |
| WeDLM-8B-Instruct-MLX | [zimengxiong/WeDLM-8B-Instruct-MLX](https://huggingface.co/zimengxiong/WeDLM-8B-Instruct-MLX) | ~15.2 GB |

## Usage

### Chat Interface

```bash
# Default (4-bit)
python chat.py

# Specify quantization
python chat.py --model 4bit
python chat.py --model 8bit
python chat.py --model fp16
```

### Programmatic Usage

```python
from mlx_lm import load, generate

model, tokenizer = load("zimengxiong/WeDLM-8B-Instruct-MLX-4bit")
response = generate(model, tokenizer, prompt="What is machine learning?", max_tokens=256)
print(response)
```

## Benchmark

### MLX vs PyTorch MPS Performance

Benchmark comparing MLX and PyTorch MPS backends on WeDLM-8B-Instruct (256 tokens generated, Apple Silicon):

| Backend | Precision | Throughput | vs PyTorch MPS |
|---------|-----------|------------|----------------|
| **MLX** | 4-bit | **60.9 tok/s** | **3.75x faster** |
| **MLX** | 8-bit | 45.6 tok/s | 2.81x faster |
| **MLX** | fp16 | 26.6 tok/s | 1.64x faster |
| PyTorch MPS | fp16 | 16.2 tok/s | baseline |

Run the benchmark yourself:

```bash
# Full comparison (requires torch)
python benchmark_comparison.py --max-tokens 256

# MLX only
python benchmark_comparison.py --max-tokens 256 --mlx-only
```

### Performance Notes

- **TTFT**: ~185ms (time to first token)
- **4-bit quantization** provides the best throughput with minimal quality loss
- MLX's Metal optimization provides significant speedups over PyTorch MPS

## Architecture

The MLX port preserves WeDLM's core innovations:

1. **Window-based decoding**: Fixed-size window (16-32 tokens) processed in parallel per forward pass
2. **Entropy-based selection**: Positions filled based on model confidence (low entropy = high confidence)
3. **Topological reordering**: Physical KV cache layout optimized while logical positions maintained via explicit RoPE indices

## Citation

```bibtex
@article{wedlm2024,
  title={WeDLM: Window-based Efficient Diffusion Language Model with Topological Reordering},
  author={Tencent AI Lab},
  journal={arXiv preprint arXiv:2512.22737},
  year={2024}
}
```

## License

This project follows the license of the original WeDLM model and mlx-lm library.
