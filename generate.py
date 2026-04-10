#!/usr/bin/env python
"""Generate text with Nano-GPT model."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.inference import main

if __name__ == "__main__":
    main()
