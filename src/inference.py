"""Inference script for Nano-GPT text generation."""

import torch
import os
from pathlib import Path

from src.config import Config
from src.model import NanoGPT
from src.tokenizer import Tokenizer


class Generator:
    """Text generation wrapper."""
    
    def __init__(self, checkpoint_path: str, config_path: str = "config.yaml", 
                 device: str = None):
        """Initialize generator with checkpoint.
        
        Args:
            checkpoint_path: Path to model checkpoint
            config_path: Path to config file
            device: Device to use (auto-detect if None)
        """
        # Load config
        self.config = Config.from_yaml(config_path)
        
        # Determine device
        if device is None:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = NanoGPT(self.config).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        print(f"✓ Loaded model from {checkpoint_path}")
        
        # Load tokenizer
        self.tokenizer = Tokenizer("gpt2")
    
    def generate(self, prompt: str, max_tokens: int = 100, 
                 temperature: float = 0.8, top_k: int = 40) -> str:
        """Generate text from prompt.
        
        Args:
            prompt: Starting text
            max_tokens: Max tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Keep only top-k logits
            
        Returns:
            Generated text
        """
        # Encode prompt
        prompt_tokens = self.tokenizer.encode(prompt)
        token_ids = torch.tensor([prompt_tokens], dtype=torch.long).to(self.device)
        
        print(f"Prompt tokens: {len(prompt_tokens)}")
        print(f"Generating {max_tokens} tokens...")
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                token_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k
            )
        
        # Decode
        generated_tokens = generated[0].cpu().numpy().tolist()
        text = self.tokenizer.decode(generated_tokens)
        
        return text
    
    def interactive_generate(self, max_tokens: int = 100, 
                            temperature: float = 0.8):
        """Interactive text generation loop."""
        print("\n" + "="*60)
        print("Interactive Text Generation")
        print("Enter a prompt and press Enter to generate text")
        print("Type 'quit' to exit")
        print("="*60 + "\n")
        
        while True:
            prompt = input("Prompt: ").strip()
            
            if prompt.lower() == "quit":
                break
            
            if not prompt:
                print("Please enter a prompt\n")
                continue
            
            generated = self.generate(prompt, max_tokens, temperature)
            print(f"\nGenerated:\n{generated}\n")


def main():
    """Main inference function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate text with Nano-GPT")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--prompt", type=str, default=None,
                       help="Prompt text (if not provided, interactive mode)")
    parser.add_argument("--max_tokens", type=int, default=100,
                       help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                       help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=40,
                       help="Top-k sampling")
    
    args = parser.parse_args()
    
    # Check checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: checkpoint not found at {args.checkpoint}")
        return
    
    # Create generator
    generator = Generator(args.checkpoint, args.config)
    
    if args.prompt:
        # Single generation
        text = generator.generate(
            args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k
        )
        print(f"\n{text}")
    else:
        # Interactive mode
        generator.interactive_generate(
            max_tokens=args.max_tokens,
            temperature=args.temperature
        )


if __name__ == "__main__":
    main()
