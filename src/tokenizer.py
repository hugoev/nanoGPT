"""Tokenizer module using tiktoken for fast BPE tokenization."""

import tiktoken
from typing import List
import numpy as np

class Tokenizer:
    """GPT-2 tokenizer using tiktoken."""
    
    def __init__(self, encoding_name: str = "gpt2"):
        """Initialize tokenizer with specified encoding."""
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.encoding.n_vocab
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        return self.encoding.encode(text)
    
    def decode(self, tokens: List[int]) -> str:
        """Decode token IDs back to text."""
        return self.encoding.decode(tokens)
    
    def encode_text_to_file(self, text: str, output_path: str) -> None:
        """Encode text and save as binary file of uint16."""
        tokens = self.encode(text)
        tokens_array = np.array(tokens, dtype=np.uint16)
        tokens_array.tofile(output_path)
        print(f"Encoded {len(tokens)} tokens to {output_path}")
    
    def load_tokens_from_file(self, path: str) -> np.ndarray:
        """Load tokenized data from binary file."""
        data = np.fromfile(path, dtype=np.uint16)
        return data
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return self.vocab_size


def tokenize_dataset(input_path: str, output_path: str, 
                     encoding_name: str = "gpt2") -> None:
    """Tokenize a dataset file and save as binary."""
    tokenizer = Tokenizer(encoding_name)
    
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    tokenizer.encode_text_to_file(text, output_path)
