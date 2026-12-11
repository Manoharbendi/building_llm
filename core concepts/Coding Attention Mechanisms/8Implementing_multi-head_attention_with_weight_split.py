import torch
import torch.nn as nn

# ---------------------------------------------------------
# Setup
# ---------------------------------------------------------
torch.manual_seed(123)

d_in  = 6
d_out = 4

inputs = torch.rand(3, d_in)                    # (num_tokens=3, d_in=6)
batch  = torch.stack((inputs, inputs), dim=0)   # (2, 3, 6)
print("batch.shape:", batch.shape)
print()

# ---------------------------------------------------------
# MultiHeadAttention with weight splits
# ---------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout,
                 num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads   # per-head projection dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Final linear layer to combine head outputs
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout  = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        # Project to Q, K, V — each (b, num_tokens, d_out)
        queries = self.W_query(x)
        keys    = self.W_key(x)
        values  = self.W_value(x)

        # Unroll last dim into (num_heads, head_dim)
        # (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys    = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values  = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose so heads are their own dimension:
        # (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        queries = queries.transpose(1, 2)
        keys    = keys.transpose(1, 2)
        values  = values.transpose(1, 2)

        # Scaled dot-product attention (per head)
        # (b, num_heads, num_tokens, head_dim) @ (b, num_heads, head_dim, num_tokens)
        # -> (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)

        # Apply causal mask (truncate to current num_tokens)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)   # NOTE: -inf, not +inf

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5,
            dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        # (b, num_heads, num_tokens, num_tokens) @ (b, num_heads, num_tokens, head_dim)
        # -> (b, num_heads, num_tokens, head_dim)
        context_vec = attn_weights @ values

        # Transpose back: (b, num_heads, num_tokens, head_dim) -> (b, num_tokens, num_heads, head_dim)
        context_vec = context_vec.transpose(1, 2)

        # Combine heads: (b, num_tokens, num_heads, head_dim) -> (b, num_tokens, d_out)
        # .contiguous() is required because .view() can't work on non-contiguous tensors
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)

        # Optional final projection
        context_vec = self.out_proj(context_vec)

        return context_vec


# ---------------------------------------------------------
# Run it
# ---------------------------------------------------------
torch.manual_seed(123)

batch_size, context_length, d_in = batch.shape
d_out = 4

mha = MultiHeadAttention(
    d_in, d_out, context_length,
    dropout=0.0, num_heads=2
)
context_vecs = mha(batch)

print("context_vecs:\n", context_vecs)
print("context_vecs.shape:", context_vecs.shape)