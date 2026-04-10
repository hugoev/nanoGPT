# Nano-GPT: Building a Functional Transformer on M1 Mac

A complete implementation of a decoder-only transformer (GPT-style) optimized for Mac with Apple Silicon (M1/M2/M3). This project follows best practices for training on unified memory architectures.

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone/navigate to project
cd ~/Documents/nanogpt

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Model

```bash
# Start training
python train.py

# The script will:
# - Download TinyShakespeare dataset (1MB)
# - Tokenize it using GPT-2 tokenizer
# - Train for 10 epochs
# - Save checkpoints every 500 steps
```

### 3. Generate Text

```bash
# Interactive mode
python generate.py --checkpoint checkpoints/ckpt_step_*.pt

# Or with specific prompt
python generate.py \
  --checkpoint checkpoints/best_model.pt \
  --prompt "To be or not to be" \
  --max_tokens 100 \
  --temperature 0.8
```

## 📋 Project Structure

```
nanogpt/
├── src/
│   ├── config.py           # Configuration management
│   ├── model.py            # Transformer architecture
│   ├── tokenizer.py        # GPT-2 tokenizer
│   ├── dataset.py          # Data loading
│   ├── train.py            # Training loop
│   ├── inference.py        # Text generation
│   └── utils.py            # Helper functions
├── data/                   # Dataset storage
├── checkpoints/            # Model checkpoints
├── config.yaml             # Configuration file
├── train.py                # Training entry point
├── generate.py             # Inference entry point
├── prepare_data.py         # Data preparation utility
└── README.md               # This file
```

## 🏗️ Model Architecture

### Parameters
- **Model Size**: ~10M parameters (configurable: 10M-124M)
- **Embedding Dimension**: 384
- **Attention Heads**: 6
- **Transformer Layers**: 6
- **Context Window**: 256 tokens
- **Feed-Forward Dimension**: 4 × embedding_dim

### Components
1. **Token Embeddings**: Maps tokens to dense vectors
2. **Position Embeddings**: Encodes token positions
3. **Multi-Head Attention**: 6 parallel attention heads with causal masking
4. **Feed-Forward Networks**: Dense layers with GELU activation
5. **Layer Normalization**: Post-attention and feed-forward
6. **Residual Connections**: Throughout for gradient flow

## 💻 Hardware Optimization for M1

### Key Features
✅ **MPS Backend**: Uses Metal Performance Shaders for GPU acceleration  
✅ **Unified Memory**: Enables larger batch sizes (16GB shared)  
✅ **Automatic Fallback**: `PYTORCH_ENABLE_MPS_FALLBACK=1` handles unsupported ops  
✅ **Memory Efficient**: Optimized batch sizes (32x8 optimal on 16GB)  
✅ **Silent & Cool**: No fan noise, efficient passive cooling  

### Memory Usage Estimate
```
For batch_size=32, seq_len=256:
- Model Parameters: ~40MB
- Activations: ~2GB
- Gradients: ~40MB
- Optimizer State: ~80MB
- Total: ~2.2GB (easily fits in 16GB)
```

### Training Speed
- **Throughput**: 500-800 tokens/sec (depending on batch size)
- **Expected Training Time**: 2-4 hours for full TinyShakespeare (~1.1M tokens)

## 📊 Training Configuration

Edit `config.yaml` to customize:

```yaml
model:
  n_layers: 6              # Number of transformer blocks
  n_heads: 6               # Attention heads
  embedding_dim: 384       # Hidden dimension
  context_window: 256      # Max sequence length
  
training:
  batch_size: 32           # Batch size (adjust for your RAM)
  learning_rate: 6e-4      # Learning rate
  max_epochs: 10           # Training epochs
  eval_interval: 500       # Evaluate every N steps
```

## 🎯 Implementation Milestones

### ✅ Completed
1. **Tokenizer** (`src/tokenizer.py`)
   - GPT-2 BPE tokenization via tiktoken
   - Binary encoding for efficiency
   - Dataset download (TinyShakespeare/TinyStories)

2. **Forward Pass** (`src/model.py`)
   - Multi-Head Attention with causal masking
   - Feed-Forward layers with GELU
   - Positional embeddings
   - Residual connections

3. **Training Loop** (`src/train.py`)
   - Backpropagation with gradient clipping
   - Learning rate scheduling (Cosine Annealing)
   - Checkpoint saving
   - Validation loop
   - W&B integration (optional)

4. **Inference** (`src/inference.py`)
   - Autoregressive generation
   - Top-k sampling
   - Temperature control
   - Interactive mode

## 🧪 Testing & Debugging

### Check GPU Setup
```python
import torch
print(torch.backends.mps.is_available())  # Should be True
torch.randn(1000, 1000, device='mps')      # Test GPU allocation
```

### Run Quick Test
```bash
# Test model forward pass
python -c "
from src.config import Config
from src.model import NanoGPT
import torch

config = Config.default()
model = NanoGPT(config).to('mps')
x = torch.randint(0, 50257, (2, 256), device='mps')
logits, loss = model(x)
print(f'✓ Forward pass works! Loss: {loss:.4f}')
"
```

### Known Issues & Solutions

| Issue | Solution |
|-------|----------|
| `CUDA out of memory` | You're on a different device; this should use MPS |
| MPS operation not supported | `PYTORCH_ENABLE_MPS_FALLBACK=1` (already set) |
| Slow training | Reduce batch size or use smaller model |
| Dataset download fails | Check internet; manually download from GitHub |

## 📈 Expected Results

### Training Curve
- **Initial Loss**: ~4.5 (random chance for 50k vocab)
- **After 1 epoch**: ~2.0
- **After 10 epochs**: ~1.2-1.5
- **Generation Quality**: Coherent with repetition after 5+ epochs

### Example Output (after training)
```
Prompt: "To be or"
Generated: "To be or not to be, I am thy lord and master. 
Come, let us forth and slay our enemies!"
```

## 🔄 Comparing to Standard PC

| Feature | RTX 3060 | M1 Pro |
|---------|----------|--------|
| VRAM | 12GB (hard limit) | 16GB+ (shared) |
| Cooling | Loud fans | Silent |
| Power | 170W TDP | 20W avg |
| Throughput | ★★★★★ | ★★★★☆ |
| Development | Easy (CUDA mature) | Emerging (MPS improving) |

## 📚 Learning Resources

- **Attention Mechanism**: [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)
- **Language Modeling**: [Karpathy's Char-RNN](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- **PyTorch MPS**: [Apple ML Compute Documentation](https://developer.apple.com/metal/pytorch/)
- **Training Tips**: [Karpathy's Transformer Tutorial](https://github.com/karpathy/nanoGPT)

## 🚀 Next Steps

### Model Improvements
- [ ] Implement Multi-Query Attention for faster inference
- [ ] Add Rotary Position Embeddings (RoPE)
- [ ] Implement Flash Attention for faster training
- [ ] Add Quantization support (int8/int4)

### Features
- [ ] Fine-tuning on custom datasets
- [ ] Model quantization for smaller models
- [ ] Distributed training (multi-GPU)
- [ ] ONNX export for deployment

### Performance
- [ ] Profile bottlenecks with PyTorch profiler
- [ ] Optimize batch sizes per GPU characteristics
- [ ] Implement gradient checkpointing
- [ ] Mixed precision training (float16)

## 📝 License

MIT License - Feel free to use for learning and research.

## 🙋 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review PyTorch MPS documentation
3. Check model output shapes with `print(x.shape)`
4. Ensure PYTORCH_ENABLE_MPS_FALLBACK=1 is set

---

**Happy Training! 🎉**
