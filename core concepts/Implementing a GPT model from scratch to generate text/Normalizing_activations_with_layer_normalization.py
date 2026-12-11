# Why do we normalize?

# To keep the values on a more consistent scale, which helps neural networks train more stably.

import torch
import torch.nn as nn


# ---------------------------------------------------------
# 1. Basic setup: a small batch and a Linear+ReLU layer
# ---------------------------------------------------------
torch.manual_seed(123)

batch_example = torch.randn(2, 5)   # (batch=2, features=5)
print("batch_example:\n", batch_example)
print()

layer = nn.Sequential(nn.Linear(5, 6), nn.ReLU())
out = layer(batch_example)

print("out:\n", out)
print("out.shape:", out.shape)
print()

# ---------------------------------------------------------
# 2. Manual normalization demo (mean, var)
# ---------------------------------------------------------
mean = out.mean(dim=-1, keepdim=True)
var  = out.var(dim=-1, keepdim=True)

print("mean:\n", mean)
print("var:\n", var)

# Normalize WITHOUT eps (just to show variance ≈ 1)
normed = (out - mean) / torch.sqrt(var)
print("normed:\n", normed)
print("normed.var(dim=-1, unbiased=False):\n",
      normed.var(dim=-1, keepdim=True, unbiased=False))
print()

# ---------------------------------------------------------
# 3. LayerNorm class (the actual implementation)
# ---------------------------------------------------------
torch.set_printoptions(sci_mode=False)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))    # gamma
        self.shift = nn.Parameter(torch.zeros(emb_dim))   # beta

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var  = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


# ---------------------------------------------------------
# 4. Apply LayerNorm to the example output
# ---------------------------------------------------------
ln = LayerNorm(emb_dim=6)
outputs_normed = ln(out)

print("outputs_normed:\n", outputs_normed)
print()
print("outputs_normed.mean(dim=-1, keepdim=True):\n",
      outputs_normed.mean(dim=-1, keepdim=True))
print()
print("outputs_normed.var(dim=-1, keepdim=True):\n",
      outputs_normed.var(dim=-1, keepdim=True))