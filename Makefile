.PHONY: help setup test train generate clean

help:
	@echo "Nano-GPT Makefile Commands"
	@echo "=========================="
	@echo "make setup        - Setup environment and install dependencies"
	@echo "make test         - Run verification tests"
	@echo "make train        - Start training"
	@echo "make generate     - Interactive text generation"
	@echo "make download     - Download dataset only"
	@echo "make clean        - Remove generated files"
	@echo ""

setup:
	bash setup.sh

test:
	python test.py

train:
	PYTORCH_ENABLE_MPS_FALLBACK=1 python train.py

generate:
	@echo "First, run: make train"
	@echo "Then: python generate.py --checkpoint checkpoints/ckpt_*.pt"

download:
	python -c "from src.dataset import download_tinyshakespeare; download_tinyshakespeare('./data')"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .wandb wandb

clean-all: clean
	rm -rf checkpoints data/*_encoded.bin
	@echo "✓ Cleaned model artifacts"
