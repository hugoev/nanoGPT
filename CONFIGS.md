# Example Configurations for Different Use Cases

This file contains pre-configured setups for different training scenarios.

## 1. Quick Experiment (30 minutes)

**Use case**: Test everything works quickly

Create `config_quick.yaml`:
```yaml
model:
  n_layers: 2
  n_heads: 2
  embedding_dim: 128
  context_window: 128
  vocab_size: 50257
  n_parameters: 500_000

training:
  batch_size: 32
  learning_rate: 6e-4
  max_epochs: 1
  eval_interval: 100
  eval_iters: 50
  
hardware:
  device: mps
  dtype: float32
  
data:
  dataset: tinyshakespeare
  data_dir: ./data
  split_ratio: 0.9

logging:
  use_wandb: false
  log_interval: 50
  checkpoint_dir: ./checkpoints
```

Run: `python -c "from src.config import Config; c = Config.from_yaml('config_quick.yaml'); print(f'Params: {50_000}')" `

## 2. Balanced (Default - 6 hours)

**Use case**: Good quality with reasonable training time

This is what's in `config.yaml` - 10M parameters, well-tuned.

## 3. "Baby GPT" (2 hours)

**Use case**: Very fast iteration, understand training dynamics

```yaml
model:
  n_layers: 3
  n_heads: 3
  embedding_dim: 192
  context_window: 256
  vocab_size: 50257
  n_parameters: 2_000_000

training:
  batch_size: 64  # Larger batch with fewer params
  learning_rate: 8e-4
  max_epochs: 5
  eval_interval: 200
  
hardware:
  device: mps
  dtype: float32
```

## 4. "Medium GPT" (12 hours)

**Use case**: Better quality, still reasonable time

```yaml
model:
  n_layers: 8
  n_heads: 8
  embedding_dim: 512
  context_window: 256
  vocab_size: 50257
  n_parameters: 25_000_000  # 25M

training:
  batch_size: 32
  learning_rate: 5e-4
  max_epochs: 15
  eval_interval: 500
  
hardware:
  device: mps
  dtype: float32
```

## 5. "GPT-2 Small" (24+ hours)

**Use case**: Near GPT-2 quality, edge of M1 capability

```yaml
model:
  n_layers: 12
  n_heads: 12
  embedding_dim: 768
  context_window: 512
  vocab_size: 50257
  n_parameters: 124_000_000  # 124M (GPT-2 size)

training:
  batch_size: 16  # Reduce batch for larger model
  learning_rate: 3e-4
  max_epochs: 20
  eval_interval: 500
  eval_iters: 100
  
hardware:
  device: mps
  dtype: float32  # Consider CPU offloading for this size
```

⚠️ **Warning**: 124M params needs ~5-6GB for training data. May need to reduce batch size further.

## 6. Long Context (256→1024)

**Use case**: Better for long-range dependencies

```yaml
model:
  n_layers: 6
  n_heads: 6
  embedding_dim: 384
  context_window: 1024  # 4x longer!
  vocab_size: 50257
  n_parameters: 10_000_000

training:
  batch_size: 8   # Reduce for longer sequences (memory quadratic)
  learning_rate: 6e-4
  max_epochs: 10
  eval_interval: 500

hardware:
  device: mps
  dtype: float32
```

**Impact**: 4x context = ~16x attention memory. Use smaller batch size.

## 7. Energy Efficient (laptop power, silent)

**Use case**: Training on battery

```yaml
model:
  n_layers: 4
  n_heads: 4
  embedding_dim: 256
  context_window: 256
  vocab_size: 50257
  n_parameters: 5_000_000

training:
  batch_size: 16  # Smaller batches = lower power spikes
  learning_rate: 6e-4
  max_epochs: 5
  eval_interval: 200
  
hardware:
  device: mps
  dtype: float32
```

## 8. TinyStories Optimized

**Use case**: Better for story generation

```yaml
model:
  n_layers: 8
  n_heads: 8
  embedding_dim: 512
  context_window: 512
  vocab_size: 50257
  n_parameters: 30_000_000

training:
  batch_size: 32
  learning_rate: 4e-4
  max_epochs: 10
  eval_interval: 250
  
data:
  dataset: tinystories  # Better quality data
  split_ratio: 0.9
```

## Switching Configs

### Option 1: Copy Config
```bash
cp config.yaml config_backup.yaml
cp config_quick.yaml config.yaml
python train.py
```

### Option 2: Custom Config Path
```bash
# Modify train.py to accept --config argument
python train.py --config config_quick.yaml
```

### Option 3: Inline Overrides (Advanced)
```python
from src.config import Config

config = Config.from_yaml("config.yaml")
config.model.n_layers = 2  # Override
config.training.max_epochs = 1

# Use modified config
trainer = Trainer(config)
```

## Sizing Guidelines

To estimate training time:
```
Time ≈ (Total Tokens) / (Tokens/sec) × (num_epochs)

Where:
- Total Tokens = 1.1M (TinyShakespeare)
- Tokens/sec ≈ batch_size × seq_len × throughput
- Typical throughput: 100-200 sequences/sec
```

### Examples

**Quick (500K params, 4 epochs, batch_size=32)**:
```
1.1M × 4 / (32 × 256 × 150) = 0.5 hours
```

**Balanced (10M params, 10 epochs, batch_size=32)**:
```
1.1M × 10 / (32 × 256 × 150) = ~5-6 hours
```

**Large (124M params, 20 epochs, batch_size=16)**:
```
1.1M × 20 / (16 × 256 × 150) = ~20-24 hours
```

## Troubleshooting by Size

| Issue | Likely Cause | Solution |
|-------|---|---|
| Can't allocate batch | Too large model | Reduce batch_size or n_layers |
| Very slow training | CPU fallback | Check MPS setup in test.py |
| Poor generation quality | Too small model | Increase embedding_dim or n_layers |
| Training diverges | LR too high | Reduce learning_rate by 2x |
| Training plateaus | LR too low | Increase learning_rate by 1.5x |

---

**Pro Tip**: Start with config_quick.yaml to verify setup, then scale up!
