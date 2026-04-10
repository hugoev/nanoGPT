"""Dataset loading for TinyShakespeare and other text datasets."""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from src.tokenizer import Tokenizer


class TextDataset(Dataset):
    """PyTorch dataset for tokenized text data."""
    
    def __init__(self, data: np.ndarray, context_window: int, 
                 data_path: str = None, split: str = "train"):
        """Initialize dataset.
        
        Args:
            data: Tokenized data as numpy array
            context_window: Context window size
            data_path: Path to data file (for caching)
            split: "train" or "val"
        """
        self.data = data
        self.context_window = context_window
        self.split = split
    
    def __len__(self):
        """Dataset length."""
        return len(self.data) - self.context_window
    
    def __getitem__(self, idx):
        """Get a sample.
        
        Returns:
            x: Token IDs (context_window,)
            y: Target token IDs (context_window,) - shifted by 1
        """
        x = self.data[idx:idx + self.context_window]
        y = self.data[idx + 1:idx + self.context_window + 1]
        
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def download_tinyshakespeare(data_dir: str = "./data") -> str:
    """Download TinyShakespeare dataset if not present.
    
    Args:
        data_dir: Directory to save dataset
        
    Returns:
        Path to the dataset
    """
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, "tinyshakespeare.txt")
    
    if os.path.exists(filepath):
        print(f"Dataset already exists at {filepath}")
        return filepath
    
    print("Downloading TinyShakespeare dataset...")
    import urllib.request
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    urllib.request.urlretrieve(url, filepath)
    print(f"Downloaded to {filepath}")
    return filepath


def download_tinystories(data_dir: str = "./data") -> str:
    """Download TinyStories dataset using Hugging Face datasets library.
    
    Args:
        data_dir: Directory to save dataset
        
    Returns:
        Path to the dataset
    """
    from datasets import load_dataset
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, "tinystories.txt")
    
    if os.path.exists(filepath):
        print(f"Dataset already exists at {filepath}")
        return filepath
    
    print("Downloading TinyStories dataset...")
    dataset = load_dataset("wut-ukg/small_tinystories", split="train", streaming=True)
    
    with open(filepath, "w", encoding="utf-8") as f:
        count = 0
        for sample in dataset:
            f.write(sample["text"] + "\n")
            count += 1
            if count >= 10000:  # Limit to 10k stories for faster experimentation
                break
    
    print(f"Downloaded to {filepath}")
    return filepath


def prepare_data(dataset_name: str = "tinyshakespeare", 
                 data_dir: str = "./data",
                 context_window: int = 256,
                 split_ratio: float = 0.9,
                 batch_size: int = 32,
                 device: str = "mps") -> tuple:
    """Prepare data loaders for training and validation.
    
    Args:
        dataset_name: "tinyshakespeare" or "tinystories"
        data_dir: Directory for data
        context_window: Context window size
        split_ratio: Train/val split ratio
        batch_size: Batch size
        device: Device to load data to
        
    Returns:
        (train_loader, val_loader, tokenizer)
    """
    # Download if needed
    if dataset_name == "tinyshakespeare":
        data_path = download_tinyshakespeare(data_dir)
    elif dataset_name == "tinystories":
        data_path = download_tinystories(data_dir)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Tokenize
    tokenizer = Tokenizer("gpt2")
    encoded_path = data_path.replace(".txt", "_encoded.bin")
    
    if not os.path.exists(encoded_path):
        from src.tokenizer import tokenize_dataset
        tokenize_dataset(data_path, encoded_path)
    
    # Load encoded data
    data = np.fromfile(encoded_path, dtype=np.uint16)
    print(f"Loaded {len(data)} tokens from {encoded_path}")
    
    # Split
    split_idx = int(len(data) * split_ratio)
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    # Create datasets and loaders
    train_dataset = TextDataset(train_data, context_window, split="train")
    val_dataset = TextDataset(val_data, context_window, split="val")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # M1 Macs work better with num_workers=0
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    return train_loader, val_loader, tokenizer
