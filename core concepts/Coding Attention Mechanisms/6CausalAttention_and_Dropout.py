import torch
import torch.nn as nn

# ---------------------------------------------------------
# Setup: build a batch of shape (batch, num_tokens, d_in)
# ---------------------------------------------------------
torch.manual_seed(789)

d_in  = 6
d_out = 4
inputs = torch.rand(3, d_in)                    # (num_tokens=3, d_in=6)

batch = torch.stack((inputs, inputs), dim=0)    # (2, 3, 6)
print("batch.shape:", batch.shape)
print()

# ---------------------------------------------------------
# CausalAttention class
# ---------------------------------------------------------
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)

        # Register a fixed causal mask as a buffer (moves with .to(device), not trained)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape       # x: (batch, num_tokens, d_in)

        queries = self.W_query(x)           # (b, num_tokens, d_out)
        keys    = self.W_key(x)             # (b, num_tokens, d_out)
        values  = self.W_value(x)           # (b, num_tokens, d_out)

        # attention scores per batch element (transpose last two dims)
        attn_scores = queries @ keys.transpose(1, 2)   # (b, num_tokens, num_tokens)

        # In-place mask: fill future positions with -inf
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens],
            -torch.inf
        )

        # Softmax AFTER masking (scaled by sqrt(d_k))
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5,
            dim=-1
        )

        # Dropout on attention weights
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        context_vec = attn_weights @ values  # (b, num_tokens, d_out)
        return context_vec


# ---------------------------------------------------------
# Run it
# ---------------------------------------------------------
torch.manual_seed(789)
context_length = batch.shape[1]   # 3
dropout = 0.0                     # use 0.0 for deterministic output

ca = CausalAttention(d_in, d_out, context_length, dropout)
out = ca(batch)

print("Output shape:", out.shape)
print("Output:\n", out)