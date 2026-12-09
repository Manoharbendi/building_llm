import torch
import torch.nn as nn

# ---------------------------------------------------------
# Input setup (needed since the original code references
# `inputs`, `d_in`, `d_out` without defining them)
# ---------------------------------------------------------
torch.manual_seed(123)

d_in  = 6    # input embedding dimension
d_out = 4    # output (attention) dimension

inputs = torch.rand(3, d_in)   # (batch=3, d_in=6)

# ---------------------------------------------------------
# Version 1: Manual nn.Parameter weights
# ---------------------------------------------------------
class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key   = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        queries = x @ self.W_query          # (B, d_out)
        keys    = x @ self.W_key            # (B, d_out)
        values  = x @ self.W_value          # (B, d_out)

        d_k = keys.shape[-1]                # scaling factor
        attn_scores  = queries @ keys.T     # (B, B)
        attn_weights = torch.softmax(attn_scores / d_k**0.5, dim=-1)

        context_vec = attn_weights @ values # (B, d_out)
        return context_vec


torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in, d_out)
print("SelfAttention_v1 output:\n", sa_v1(inputs))
print()

# ---------------------------------------------------------
# Version 2: Using nn.Linear (recommended)
# ---------------------------------------------------------
class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        queries = self.W_query(x)           # (B, d_out)
        keys    = self.W_key(x)             # (B, d_out)
        values  = self.W_value(x)           # (B, d_out)

        d_k = keys.shape[-1]
        attn_scores  = queries @ keys.T     # (B, B)
        attn_weights = torch.softmax(attn_scores / d_k**0.5, dim=-1)

        context_vec = attn_weights @ values # (B, d_out)
        return context_vec


torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
print("SelfAttention_v2 output:\n", sa_v2(inputs))