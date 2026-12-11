import torch
import torch.nn as nn

# ---------------------------------------------------------
# Setup (same as before)
# ---------------------------------------------------------
torch.manual_seed(123)

d_in  = 6
d_out = 4

inputs = torch.rand(3, d_in)                    # (num_tokens=3, d_in=6)
batch  = torch.stack((inputs, inputs), dim=0)   # (2, 3, 6)
print("batch.shape:", batch.shape)
print()

# ---------------------------------------------------------
# CausalAttention (from previous step, unchanged)
# ---------------------------------------------------------
class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        keys    = self.W_key(x)
        values  = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens],
            -torch.inf
        )

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5,
            dim=-1
        )
        attn_weights = self.dropout(attn_weights)
        context_vec = attn_weights @ values
        return context_vec


# ---------------------------------------------------------
# MultiHeadAttentionWrapper: run N heads in parallel,
# then concatenate along the last dimension
# ---------------------------------------------------------
class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout,
                 num_heads=2, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList([
            CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
            for _ in range(num_heads)
        ])

    def forward(self, x):
        # Each head: (b, num_tokens, d_out)
        # Concat on last dim → (b, num_tokens, num_heads * d_out)
        return torch.cat([head(x) for head in self.heads], dim=-1)


# ---------------------------------------------------------
# Run it
# ---------------------------------------------------------
torch.manual_seed(123)

context_length = batch.shape[1]   # 3
d_in, d_out    = 6, 2             # NOTE: d_in must match batch's last dim (6)
dropout        = 0.0

mha = MultiHeadAttentionWrapper(
    d_in, d_out, context_length,
    dropout=dropout, num_heads=2
)
out = mha(batch)

print("Output shape:", out.shape)
print("Output:\n", out)