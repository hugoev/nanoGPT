#!/usr/bin/env python
"""Prepare dataset by tokenizing text."""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.tokenizer import tokenize_dataset


def main():
    parser = argparse.ArgumentParser(description="Tokenize text dataset")
    parser.add_argument("--input", type=str, required=True,
                       help="Path to input text file")
    parser.add_argument("--output", type=str, required=True,
                       help="Path to output binary file")
    parser.add_argument("--encoding", type=str, default="gpt2",
                       help="Tokenizer encoding (default: gpt2)")
    
    args = parser.parse_args()
    
    print(f"Tokenizing {args.input}...")
    tokenize_dataset(args.input, args.output, args.encoding)
    print(f"✓ Tokenized data saved to {args.output}")


if __name__ == "__main__":
    main()
