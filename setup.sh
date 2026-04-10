#!/bin/bash
# Setup script for Nano-GPT project on M1 Mac

set -e

echo "🚀 Setting up Nano-GPT Project"
echo "=============================="

# Check Python version
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1-2)
echo "✓ Python version: $PYTHON_VERSION"

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "⚠️  Warning: Python 3.10+ recommended (found $PYTHON_VERSION)"
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip setuptools wheel > /dev/null 2>&1

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r requirements.txt

# Set MPS fallback
export PYTORCH_ENABLE_MPS_FALLBACK=1

# Test PyTorch GPU
echo ""
echo "✓ Testing PyTorch MPS..."
python3 -c "
import torch
if torch.backends.mps.is_available():
    print('✓ MPS (Metal Performance Shaders) is available!')
    x = torch.randn(100, 100, device='mps')
    print('✓ GPU memory test passed')
else:
    print('⚠️  MPS not available, will use CPU')
"

echo ""
echo "=============================="
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate environment: source venv/bin/activate"
echo "2. Start training: python train.py"
echo "3. Generate text: python generate.py --help"
echo ""
