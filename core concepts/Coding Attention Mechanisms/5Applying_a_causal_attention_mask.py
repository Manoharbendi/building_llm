import torch
import torch.nn as nn

# ---------------------------------------------------------
# Setup
# ---------------------------------------------------------
torch.manual_seed(789)

d_in  = 6
d_out = 4

inputs = torch.rand(3, d_in)   # (num_tokens=3, d_in=6)

# ---------------------------------------------------------
# Reuse SelfAttention_v2 from the previous step
# ---------------------------------------------------------
class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        queries = self.W_query(x)
        keys    = self.W_key(x)
        values  = self.W_value(x)

        d_k = keys.shape[-1]
        attn_scores  = queries @ keys.transpose(-2, -1)
        attn_weights = torch.softmax(attn_scores / d_k**0.5, dim=-1)

        context_vec = attn_weights @ values
        return context_vec


sa_v2 = SelfAttention_v2(d_in, d_out)

# ---------------------------------------------------------
# Compute raw attention scores and weights (unmasked)
# ---------------------------------------------------------
queries = sa_v2.W_query(inputs)          # (3, 4)
keys    = sa_v2.W_key(inputs)            # (3, 4)
values  = sa_v2.W_value(inputs)          # (3, 4)

attn_scores  = queries @ keys.T          # (3, 3)
d_k          = keys.shape[-1]            # 4
attn_weights = torch.softmax(attn_scores / d_k**0.5, dim=-1)

print("Unmasked attention weights:\n", attn_weights)
print()

# ---------------------------------------------------------
# Method 1: Apply lower-triangular mask then renormalize
# ---------------------------------------------------------
context_length = attn_scores.shape[0]

mask_simple = torch.tril(torch.ones(context_length, context_length))
print("mask_simple (lower triangular):\n", mask_simple)
print()

masked_simple = attn_weights * mask_simple
print("masked_simple (masked weights, NOT normalized):\n", masked_simple)
print()

# Renormalize so each row sums to 1
row_sums = masked_simple.sum(dim=-1, keepdim=True)
masked_simple_norm = masked_simple / row_sums
print("masked_simple_norm (renormalized):\n", masked_simple_norm)
print()

# ---------------------------------------------------------
# Method 2 (preferred): Mask with -inf BEFORE softmax
# ---------------------------------------------------------
# Upper triangular mask (excluding diagonal) -> positions to hide
mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
print("mask (upper triangular, to hide):\n", mask)
print()

masked = attn_scores.masked_fill(mask.bool(), -torch.inf)   # NOTE: -inf, not +inf
print("masked scores (-inf above diagonal):\n", masked)
print()

# Softmax AFTER masking -> no need to renormalize manually
attn_weights_causal = torch.softmax(masked / keys.shape[-1]**0.5, dim=-1)
print("Causal attention weights (via -inf masking):\n", attn_weights_causal)
print()

# Sanity check: each row should sum to 1 and only attend to itself & past
print("Row sums:", attn_weights_causal.sum(dim=-1))
print("Upper-triangular entries should be 0:\n",
      attn_weights_causal * torch.triu(torch.ones(context_length, context_length), diagonal=1))