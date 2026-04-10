#!/usr/bin/env python
"""Quick test to verify Nano-GPT setup."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from src.config import Config
from src.model import NanoGPT
from src.tokenizer import Tokenizer


def test_device():
    """Test device availability."""
    print("\n1️⃣  Testing device...")
    if torch.backends.mps.is_available():
        device = "mps"
        print("   ✓ MPS (Metal Performance Shaders) available")
    elif torch.cuda.is_available():
        device = "cuda"
        print("   ✓ CUDA available")
    else:
        device = "cpu"
        print("   ℹ️  Using CPU (slower, but works for testing)")
    
    # Test memory allocation
    try:
        test_tensor = torch.randn(1000, 1000, device=device)
        del test_tensor
        print(f"   ✓ GPU memory allocation works on {device}")
    except Exception as e:
        print(f"   ✗ GPU memory test failed: {e}")
        return device, False
    
    return device, True


def test_model(device):
    """Test model forward pass."""
    print("\n2️⃣  Testing model...")
    try:
        config = Config.default()
        model = NanoGPT(config).to(device)
        n_params = model.count_parameters()
        print(f"   ✓ Model created with {n_params:,} parameters")
        
        # Forward pass
        x = torch.randint(0, config.model.vocab_size, (2, 128), device=device)
        logits, loss = model(x)
        
        print(f"   ✓ Forward pass successful")
        print(f"     - Input shape: {x.shape}")
        print(f"     - Output shape: {logits.shape}")
        
        # Generation
        generated = model.generate(x[:1], max_new_tokens=10)
        print(f"   ✓ Generation works (generated {generated.shape[1] - x.shape[1]} tokens)")
        
        return True
    except Exception as e:
        print(f"   ✗ Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_tokenizer():
    """Test tokenizer."""
    print("\n3️⃣  Testing tokenizer...")
    try:
        tokenizer = Tokenizer("gpt2")
        print(f"   ✓ Tokenizer loaded (vocab size: {tokenizer.vocab_size})")
        
        text = "To be or not to be, that is the question"
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)
        
        print(f"   ✓ Encoding works: '{text[:30]}...' → {len(tokens)} tokens")
        print(f"   ✓ Decoding works: tokens → '{decoded[:30]}...'")
        
        return True
    except Exception as e:
        print(f"   ✗ Tokenizer test failed: {e}")
        return False


def test_config():
    """Test configuration."""
    print("\n4️⃣  Testing configuration...")
    try:
        config = Config.from_yaml("config.yaml")
        print(f"   ✓ Config loaded from config.yaml")
        print(f"     - Model: {config.model.n_layers}L, {config.model.n_heads}H, {config.model.embedding_dim}D")
        print(f"     - Training: batch_size={config.training.batch_size}, lr={config.training.learning_rate}")
        print(f"     - Device: {config.hardware.device}")
        return True
    except Exception as e:
        print(f"   ✗ Config test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 50)
    print("🧪 Nano-GPT Setup Verification")
    print("=" * 50)
    
    # Set MPS fallback
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    
    results = []
    
    # Test device
    device, device_ok = test_device()
    results.append(("Device", device_ok))
    
    if not device_ok:
        print("\n⚠️  Device test failed, skipping other tests")
        return False
    
    # Test config
    config_ok = test_config()
    results.append(("Config", config_ok))
    
    # Test tokenizer
    tokenizer_ok = test_tokenizer()
    results.append(("Tokenizer", tokenizer_ok))
    
    # Test model
    model_ok = test_model(device)
    results.append(("Model", model_ok))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary")
    print("=" * 50)
    
    all_ok = True
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:12} {status}")
        all_ok = all_ok and result
    
    print("=" * 50)
    
    if all_ok:
        print("\n✅ All tests passed! Ready to train.")
        print("\nNext: python train.py")
        return True
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
