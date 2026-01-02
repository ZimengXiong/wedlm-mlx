# WeDLM-MLX

MLX implementation of [WeDLM (Window-based Efficient Diffusion Language Model)](https://arxiv.org/abs/2512.22737) for Apple Silicon.

WeDLM introduces a novel approach to language model decoding that combines diffusion-style parallel generation with topological reordering for efficient inference.

## Installation

This project uses [uv](https://github.com/astral-sh/uv)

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

## Architecture

The preserves WeDLM's core innovations:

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
