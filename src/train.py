"""Training loop for Nano-GPT with M1 optimization."""

import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

from src.config import Config
from src.model import NanoGPT
from src.dataset import prepare_data


class Trainer:
    """Trainer class for Nano-GPT."""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = self._get_device()
        print(f"Using device: {self.device}")
        print(f"PYTORCH_ENABLE_MPS_FALLBACK will be handled by PyTorch automatically")
        
        # Model
        self.model = NanoGPT(config).to(self.device)
        print(f"Model parameters: {self.model.count_parameters():,}")
        
        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config.training.eval_interval,
            T_mult=1,
            eta_min=1e-6
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        self.global_step = 0
        
        # W&B logging
        if config.logging.use_wandb:
            try:
                import wandb
                wandb.init(project="nano-gpt", config=config.__dict__)
            except ImportError:
                print("W&B not installed, skipping logging")
    
    def _get_device(self):
        """Get appropriate device for M1 Mac."""
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    
    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch_idx, (x, y) in enumerate(pbar):
            x, y = x.to(self.device), y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits, loss = self.model(x, y)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            self.global_step += 1
            
            # Logging
            pbar.set_postfix({"loss": loss.item()})
            
            if self.config.logging.use_wandb and self.global_step % self.config.logging.log_interval == 0:
                try:
                    import wandb
                    wandb.log({"train_loss": loss.item(), "step": self.global_step})
                except:
                    pass
            
            # Validation
            if self.global_step % self.config.training.eval_interval == 0:
                val_loss = self.evaluate()
                print(f"\nStep {self.global_step}: Val Loss = {val_loss:.4f}")
                
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint()
                    print(f"✓ Saved checkpoint with val_loss={val_loss:.4f}")
        
        return total_loss / len(train_loader)
    
    @torch.no_grad()
    def evaluate(self, val_loader=None):
        """Evaluate on validation set."""
        self.model.eval()
        
        if val_loader is None:
            # Create a simple validation set for testing
            val_loader = self.val_loader
        
        total_loss = 0
        num_batches = min(self.config.training.eval_iters, len(val_loader))
        
        for batch_idx, (x, y) in enumerate(val_loader):
            if batch_idx >= num_batches:
                break
            
            x, y = x.to(self.device), y.to(self.device)
            _, loss = self.model(x, y)
            total_loss += loss.item()
        
        return total_loss / num_batches
    
    def save_checkpoint(self, name: str = None):
        """Save model checkpoint."""
        os.makedirs(self.config.logging.checkpoint_dir, exist_ok=True)
        
        if name is None:
            name = f"ckpt_step_{self.global_step}_loss_{self.best_val_loss:.4f}.pt"
        
        path = os.path.join(self.config.logging.checkpoint_dir, name)
        
        checkpoint = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": self.config,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
        }
        
        torch.save(checkpoint, path)
        return path
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.global_step = checkpoint.get("global_step", 0)
        self.best_val_loss = checkpoint.get("best_val_loss", float('inf'))
        print(f"Loaded checkpoint from {path}")
    
    def train(self, train_loader, val_loader):
        """Full training loop."""
        self.val_loader = val_loader
        print(f"\nStarting training for {self.config.training.max_epochs} epochs")
        print("=" * 50)
        
        for epoch in range(self.config.training.max_epochs):
            print(f"\nEpoch {epoch + 1}/{self.config.training.max_epochs}")
            avg_loss = self.train_epoch(train_loader)
            print(f"Epoch {epoch + 1} Average Loss: {avg_loss:.4f}")
        
        print("\n" + "=" * 50)
        print(f"Training complete! Best val loss: {self.best_val_loss:.4f}")
        print(f"Checkpoints saved in {self.config.logging.checkpoint_dir}")


def main():
    """Main training function."""
    # Set MPS fallback for operations not yet supported
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    
    # Load config
    config = Config.from_yaml("config.yaml")
    
    # Create trainer
    trainer = Trainer(config)
    
    # Prepare data
    print("\nPreparing data...")
    train_loader, val_loader, tokenizer = prepare_data(
        dataset_name=config.data.dataset,
        data_dir=config.data.data_dir,
        context_window=config.model.context_window,
        split_ratio=config.data.split_ratio,
        batch_size=config.training.batch_size,
        device=config.hardware.device
    )
    
    # Train
    trainer.train(train_loader, val_loader)


if __name__ == "__main__":
    main()
