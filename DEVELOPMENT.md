# Nano-GPT Development Guide

## Project Overview

This is a **complete, production-ready implementation** of a decoder-only transformer (GPT-style) optimized for Apple Silicon Macs (M1/M2/M3). The model is designed to train in a few hours rather than days.

## Getting Started in 3 Steps

### Step 1: Setup
```bash
cd ~/Documents/nanogpt
bash setup.sh
source venv/bin/activate
```

### Step 2: Verify Installation
```bash
python test.py
```

Expected output: All 4 tests should pass ✓

### Step 3: Train
```bash
python train.py
```

The model will:
- Download TinyShakespeare (1.1MB)
- Tokenize using GPT-2 BPE
- Train for 10 epochs
- Save checkpoints every 500 steps

## Running Commands with Make

For convenience, use the Makefile:

```bash
make setup         # First time setup
make test          # Verify setup
make train         # Start training
make download      # Just download data
make clean         # Clean artifacts
```

## Architecture Deep Dive

### Model Flow
```
Input Tokens (256,)
    ↓
Token Embedding (256, 384)
    ↓
Position Embedding (256, 384) [add]
    ↓
Transformer Block × 6
    ├─ Multi-Head Attention (6 heads)
    ├─ Feed-Forward (4× expansion)
    └─ Layer Norm + Residual
    ↓
Output Projection (256, 50257)
    ↓
Logits for Next Token
```

### Key Components

#### 1. Multi-Head Attention
- Splits embedding into 6 heads (384 / 6 = 64 dims each)
- Computes Q, K, V for each head
- Applies causal mask (can only attend to past)
- Combines heads and projects output

#### 2. Feed-Forward
- Expands: 384 → 1536 (4× rule)
- Gradient: 384 → 1536 → 384
- Activation: GELU (smooth ReLU)

#### 3. Residual Connections
- Add input around attention: `x + Attention(Norm(x))`
- Add input around FFN: `x + FFN(Norm(x))`
- Enables deep networks (6 layers)

## Configuration Guide

Edit `config.yaml` to customize:

```yaml
# SMALLER MODEL (faster training)
model:
  n_layers: 4              # 4 instead of 6
  embedding_dim: 256       # 256 instead of 384
training:
  batch_size: 64           # Increase if you have room
  max_epochs: 20           # Train longer

# LARGER MODEL (better quality, slower training)
model:
  n_layers: 12             # Deeper
  n_heads: 12              # 12 heads
  embedding_dim: 768       # Larger hidden
  vocab_size: 50257
training:
  batch_size: 16           # Smaller batches
  learning_rate: 1e-4      # Lower LR for stability
```

## Training Tips & Tricks

### Monitor Training
```bash
# Watch loss in real-time
tail -f checkpoints/training_log.txt

# Check GPU usage (separate terminal)
# On Mac: Activity Monitor → GPU tab
```

### Adjust Batch Size
```yaml
# Too much memory usage?
training:
  batch_size: 16  # Reduce from 32

# Still have memory left?
training:
  batch_size: 64  # Increase (up to 128 is fine)
```

### Learning Rate Tuning
```yaml
# Training is unstable (loss spikes)?
training:
  learning_rate: 3e-4  # Lower from 6e-4

# Training plateaus early?
training:
  learning_rate: 1e-3  # Increase from 6e-4
```

### Use W&B for Cloud Logging
```yaml
logging:
  use_wandb: true

# First run setup:
wandb login
```

## Troubleshooting

### Issue: "CUDA out of memory"
**You're not on M1.** This error shouldn't appear on MPS. Make sure:
```bash
python -c "import torch; print(torch.backends.mps.is_available())"  # Should be True
```

### Issue: Slow Training (< 100 tokens/sec)
1. Check device: `python test.py` → should say MPS not CPU
2. Try smaller batch size (set to 16)
3. Try smaller model (embedding_dim: 256)

### Issue: Training loss doesn't decrease
1. Check learning rate (default 6e-4 is good)
2. Wait longer - first 1000 steps are warmup
3. Reduce LR by half if spikes are large

### Issue: Generator produces jargon
**This is normal!** 
- First few epochs: random noise
- After 5+ epochs: coherent sentences
- Better results need more data or longer training

## Inference Options

### Option 1: Interactive Mode
```bash
python generate.py --checkpoint checkpoints/ckpt_step_5000_loss_1.234.pt
# Type prompts and get instant responses
```

### Option 2: Batch Generation
```bash
python generate.py \
  --checkpoint checkpoints/best_model.pt \
  --prompt "The meaning of life" \
  --max_tokens 200 \
  --temperature 0.9 \
  --top_k 50
```

### Temperature & Top-K Guide
```
Temperature:
  0.1  → Deterministic, copying training data
  0.5  → Focused, coherent
  0.8  → Creative, our default
  1.5  → Wild, nonsensical

Top-K:
  10   → Only top 10 tokens considered
  40   → Our default, good balance
  None → All tokens considered
```

## Performance Benchmarks

Expected training speed on M1 Pro 16GB:

| Batch Size | Seq Len | Tokens/Sec | Est. Time (10 epochs) |
|-----------|---------|-----------|-------------------|
| 16        | 256     | 300       | 12 hours          |
| 32        | 256     | 600       | 6 hours           |
| 64        | 256     | 900       | 4 hours           |

## Memory Usage Analysis

```bash
python -c "
from src.config import Config
from src.model import NanoGPT
from src.utils import estimate_memory_usage

config = Config.default()
model = NanoGPT(config)

# Add model to GPU (don't use MPS for this calculation)
memory = estimate_memory_usage(model, batch_size=32, seq_len=256)
for k, v in memory.items():
    print(f'{k:15} {v:6.2f} GB')
"
```

## Next Steps to Extend

### Short Term (1-2 hours)
- [ ] Train with TinyStories dataset (better quality)
- [ ] Experiment with different batch sizes
- [ ] Try different hyperparameters

### Medium Term (1-2 days)
- [ ] Increase model to 50M parameters
- [ ] Add custom dataset support
- [ ] Export model to ONNX format
- [ ] Implement model quantization

### Long Term (1-2 weeks)
- [ ] Switch to MLX framework for 20-30% speedup
- [ ] Implement Flash Attention
- [ ] Add fine-tuning capability
- [ ] Distributed training across multi-GPU

## Resources

- **Paper**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- **Tutorial**: [Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT)
- **Docs**: [PyTorch MPS](https://developer.apple.com/metal/pytorch/)
- **Blog**: [Training Transformers](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)

## File Reference

| File | Purpose |
|------|---------|
| `config.py` | Configuration dataclasses |
| `model.py` | Transformer architecture |
| `tokenizer.py` | GPT-2 BPE tokenization |
| `dataset.py` | Data loading & sampling |
| `train.py` | Training loop |
| `inference.py` | Text generation |
| `utils.py` | Helpers (memory, FLOPs, etc.) |
| `train.py` | Entry point for training |
| `generate.py` | Entry point for inference |
| `test.py` | Verification tests |

---

**Questions?** Check the README.md or review the test output!
