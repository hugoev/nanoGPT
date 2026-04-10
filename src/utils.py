"""Utility functions for model analysis and debugging."""

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> dict:
    """Count model parameters by type.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total = trainable + non_trainable
    
    return {
        "trainable": trainable,
        "non_trainable": non_trainable,
        "total": total,
    }


def estimate_flops(model: nn.Module, seq_len: int, batch_size: int) -> int:
    """Rough FLOP estimation for transformer forward pass.
    
    Args:
        model: NanoGPT model
        seq_len: Sequence length
        batch_size: Batch size
        
    Returns:
        Approximate FLOPs per forward pass
    """
    d = model.config.model.embedding_dim
    n_heads = model.config.model.n_heads
    n_layers = model.config.model.n_layers
    
    # Attention: Q,K,V projections + attention scoring + output projection
    attn_flops = 3 * batch_size * seq_len * d * d  # QKV projections
    attn_flops += 2 * batch_size * seq_len * seq_len * d  # Attention scoring
    attn_flops += batch_size * seq_len * d * d  # Output projection
    
    # Feed-forward
    ff_dim = 4 * d
    ff_flops = 2 * batch_size * seq_len * d * ff_dim  # 2 linear layers
    
    # Per layer
    per_layer_flops = attn_flops + ff_flops
    
    # Total
    total_flops = per_layer_flops * n_layers
    
    return total_flops


def print_model_summary(model):
    """Print model architecture summary."""
    print("\nModel Architecture Summary")
    print("=" * 50)
    print(f"Total Parameters: {model.count_parameters():,}")
    print(f"Model Device: {next(model.parameters()).device}")
    print(f"\nConfig:")
    print(f"  - Embedding Dimension: {model.config.model.embedding_dim}")
    print(f"  - Attention Heads: {model.config.model.n_heads}")
    print(f"  - Layers: {model.config.model.n_layers}")
    print(f"  - Context Window: {model.config.model.context_window}")
    print(f"  - Vocab Size: {model.config.model.vocab_size}")
    print("=" * 50)


def estimate_memory_usage(model, batch_size: int, seq_len: int, 
                         dtype: str = "float32") -> dict:
    """Estimate memory usage for training.
    
    Args:
        model: NanoGPT model
        batch_size: Batch size
        seq_len: Sequence length
        dtype: Data type ("float32", "float16", etc.)
        
    Returns:
        Dictionary with memory estimates in GB
    """
    bytes_per_param = 4 if dtype == "float32" else 2
    
    # Model parameters
    n_params = model.count_parameters()
    param_memory = n_params * bytes_per_param / 1e9
    
    # Activations (rough estimate)
    d = model.config.model.embedding_dim
    n_layers = model.config.model.n_layers
    activation_memory = batch_size * seq_len * d * n_layers * 5 * bytes_per_param / 1e9  # 5x for various activations
    
    # Gradients (same as parameters)
    gradient_memory = param_memory
    
    # Optimizer state (Adam: 2x parameters)
    optimizer_memory = 2 * param_memory
    
    total = param_memory + activation_memory + gradient_memory + optimizer_memory
    
    return {
        "parameters": param_memory,
        "activations": activation_memory,
        "gradients": gradient_memory,
        "optimizer": optimizer_memory,
        "total": total,
    }


def benchmark_inference(model, num_tokens: int = 100, batch_size: int = 1):
    """Benchmark inference speed.
    
    Args:
        model: NanoGPT model
        num_tokens: Number of tokens to generate
        batch_size: Batch size
    """
    import time
    
    device = next(model.parameters()).device
    model.eval()
    
    # Dummy input
    token_ids = torch.randint(0, model.config.model.vocab_size, 
                             (batch_size, model.config.model.context_window),
                             device=device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(2):
            model.generate(token_ids, max_new_tokens=10)
    
    # Benchmark
    torch.mps.synchronize() if device.type == "mps" else None
    start = time.time()
    
    with torch.no_grad():
        generated = model.generate(token_ids, max_new_tokens=num_tokens)
    
    torch.mps.synchronize() if device.type == "mps" else None
    elapsed = time.time() - start
    
    tokens_per_second = (num_tokens * batch_size) / elapsed
    
    print(f"\nInference Benchmark")
    print("=" * 50)
    print(f"Device: {device}")
    print(f"Generated Tokens: {num_tokens}")
    print(f"Batch Size: {batch_size}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Throughput: {tokens_per_second:.1f} tokens/sec")
    print("=" * 50)
