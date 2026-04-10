"""Nano-GPT model architecture with Multi-Head Attention."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import Config

class MultiHeadAttention(nn.Module):
    """Multi-Head Self-Attention mechanism."""
    
    def __init__(self, embedding_dim: int, n_heads: int):
        super().__init__()
        assert embedding_dim % n_heads == 0, "embedding_dim must be divisible by n_heads"
        
        self.embedding_dim = embedding_dim
        self.n_heads = n_heads
        self.head_dim = embedding_dim // n_heads
        
        # Linear projections for Q, K, V
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        
        # Output projection
        self.fc_out = nn.Linear(embedding_dim, embedding_dim)
        
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, query, key, value, mask=None):
        """Forward pass of multi-head attention.
        
        Args:
            query: (batch_size, seq_len, embedding_dim)
            key: (batch_size, seq_len, embedding_dim)
            value: (batch_size, seq_len, embedding_dim)
            mask: Optional attention mask
            
        Returns:
            output: (batch_size, seq_len, embedding_dim)
        """
        batch_size = query.shape[0]
        
        # Linear transformations and reshape for multi-head
        Q = self.query(query).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.key(key).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.value(value).view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        # Apply mask (for causal attention in decoder)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax and dropout
        attention = torch.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        context = torch.matmul(attention, V)
        
        # Reshape and project
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, -1, self.embedding_dim)
        output = self.fc_out(context)
        
        return output


class FeedForward(nn.Module):
    """Feed-Forward network in transformer block."""
    
    def __init__(self, embedding_dim: int, ff_dim: int = None):
        super().__init__()
        if ff_dim is None:
            ff_dim = 4 * embedding_dim
        
        self.fc1 = nn.Linear(embedding_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embedding_dim)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward."""
    
    def __init__(self, embedding_dim: int, n_heads: int):
        super().__init__()
        self.attention = MultiHeadAttention(embedding_dim, n_heads)
        self.feed_forward = FeedForward(embedding_dim)
        
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x, causal_mask=None):
        """Forward pass with residual connections and layer normalization.
        
        Args:
            x: (batch_size, seq_len, embedding_dim)
            causal_mask: Optional causal mask for decoder
            
        Returns:
            output: (batch_size, seq_len, embedding_dim)
        """
        # Self-attention with residual
        attn_out = self.attention(x, x, x, causal_mask)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)
        
        # Feed-forward with residual
        ff_out = self.feed_forward(x)
        x = x + self.dropout(ff_out)
        x = self.norm2(x)
        
        return x


class NanoGPT(nn.Module):
    """Nano-GPT model: Decoder-only transformer for text generation."""
    
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        
        # Embeddings
        self.token_embedding = nn.Embedding(config.model.vocab_size, config.model.embedding_dim)
        self.position_embedding = nn.Embedding(config.model.context_window, config.model.embedding_dim)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(config.model.embedding_dim, config.model.n_heads)
            for _ in range(config.model.n_layers)
        ])
        
        self.ln_final = nn.LayerNorm(config.model.embedding_dim)
        
        # Output projection
        self.lm_head = nn.Linear(config.model.embedding_dim, config.model.vocab_size)
        
        # Tie weights between embedding and output
        self.lm_head.weight = self.token_embedding.weight
        
        self.dropout = nn.Dropout(0.1)
        
        # Register buffer for causal mask (doesn't need gradients)
        causal_mask = torch.tril(torch.ones(config.model.context_window, config.model.context_window))
        self.register_buffer("causal_mask", causal_mask.unsqueeze(0).unsqueeze(0))
    
    def forward(self, token_ids, targets=None):
        """Forward pass.
        
        Args:
            token_ids: (batch_size, seq_len)
            targets: Optional (batch_size, seq_len) for training
            
        Returns:
            logits: (batch_size, seq_len, vocab_size)
            loss: Optional scalar loss if targets provided
        """
        batch_size, seq_len = token_ids.shape
        
        # Token and position embeddings
        token_emb = self.token_embedding(token_ids)
        pos_indices = torch.arange(seq_len, device=token_ids.device)
        pos_emb = self.position_embedding(pos_indices)
        
        x = token_emb + pos_emb
        x = self.dropout(x)
        
        # Apply causal mask (only attend to past tokens)
        causal_mask = self.causal_mask[:, :, :seq_len, :seq_len]
        
        # Transformer blocks
        for block in self.transformer_blocks:
            x = block(x, causal_mask)
        
        x = self.ln_final(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            # Shift for language modeling: predict next token
            loss = F.cross_entropy(
                logits.view(-1, self.config.model.vocab_size),
                targets.view(-1)
            )
        
        return logits, loss
    
    def generate(self, token_ids, max_new_tokens: int, temperature: float = 1.0, 
                 top_k: int = None):
        """Generate text autoregressively.
        
        Args:
            token_ids: (batch_size, seq_len) initial tokens
            max_new_tokens: Number of tokens to generate
            temperature: Softmax temperature for sampling
            top_k: Keep only top-k logits
            
        Returns:
            generated_ids: (batch_size, seq_len + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Ensure we don't exceed context window
            token_ids_cond = token_ids[:, -self.config.model.context_window:]
            
            with torch.no_grad():
                logits, _ = self(token_ids_cond)
            
            # Get logits of next token
            logits = logits[:, -1, :] / temperature
            
            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Sample
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            token_ids = torch.cat([token_ids, next_token], dim=1)
        
        return token_ids
    
    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
