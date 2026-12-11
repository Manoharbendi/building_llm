import torch
import torch.nn as nn

# ---------------------------------------------------------
# GPT-2 (124M) configuration
# ---------------------------------------------------------
GPT_CONFIG_124M = {
    "vocab_size": 50257,      # Vocabulary size
    "context_length": 1024,   # Context length
    "emb_dim": 768,           # Embedding dimension
    "n_heads": 12,            # Number of attention heads
    "n_layers": 12,           # Number of layers
    "drop_rate": 0.1,         # Dropout rate
    "qkv_bias": False,        # Query-Key-Value bias
}


# ---------------------------------------------------------
# Placeholder Transformer block (does nothing)
# ---------------------------------------------------------
class DummyTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Placeholder — no parameters

    def forward(self, x):
        # This block does nothing and just returns its input
        return x


# ---------------------------------------------------------
# Placeholder LayerNorm (does nothing)
# ---------------------------------------------------------
class DummyLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        # Mimics the LayerNorm interface but has no parameters

    def forward(self, x):
        # This layer does nothing and just returns its input
        return x


# ---------------------------------------------------------
# Dummy GPT model
# ---------------------------------------------------------
class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # Token embeddings: (vocab_size, emb_dim)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])

        # Positional embeddings: (context_length, emb_dim)
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])

        # Dropout applied to the sum of token + position embeddings
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        # Stack of N transformer blocks (placeholders for now)
        self.trf_blocks = nn.Sequential(
            *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        # Final LayerNorm (placeholder)
        self.final_norm = DummyLayerNorm(cfg["emb_dim"])

        # Output head: projects emb_dim -> vocab_size
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape

        # 1. Token embeddings: (batch, seq_len, emb_dim)
        tok_embeds = self.tok_emb(in_idx)

        # 2. Positional embeddings: (seq_len, emb_dim)
        #    torch.arange gives positions 0..seq_len-1
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )

        # 3. Combine (broadcasts over batch dim) + dropout
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)

        # 4. Pass through transformer blocks
        x = self.trf_blocks(x)

        # 5. Final LayerNorm
        x = self.final_norm(x)

        # 6. Output head -> logits over vocabulary
        logits = self.out_head(x)

        return logits


# ---------------------------------------------------------
# Tokenize sample input with GPT-2 BPE
# ---------------------------------------------------------
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)

print("Input batch:\n", batch)
print("batch.shape:", batch.shape)
print()

# ---------------------------------------------------------
# Instantiate model and run a forward pass
# ---------------------------------------------------------
torch.manual_seed(123)

model = DummyGPTModel(cfg=GPT_CONFIG_124M)
logits = model(batch)

print("Output shape:", logits.shape)
print("Output logits:\n", logits)