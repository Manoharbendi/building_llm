import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# GPT-2 (124M) config (needed for FeedForward)
# ---------------------------------------------------------
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


# ---------------------------------------------------------
# 1. GELU activation (tanh approximation of exact GELU)
# ---------------------------------------------------------
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


# ---------------------------------------------------------
# 2. Plot GELU vs ReLU
# ---------------------------------------------------------
gelu, relu = GELU(), nn.ReLU()

# Sample data
x = torch.linspace(-3, 3, 100)
y_gelu, y_relu = gelu(x), relu(x)

plt.figure(figsize=(8, 3))
for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
    plt.subplot(1, 2, i)
    plt.plot(x, y)
    plt.title(f"{label} activation function")
    plt.xlabel("x")
    plt.ylabel(f"{label}(x)")
    plt.grid(True)

plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 3. FeedForward network (Linear -> GELU -> Linear)
# ---------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


# ---------------------------------------------------------
# 4. Run it
# ---------------------------------------------------------
ffn = FeedForward(GPT_CONFIG_124M)

x = torch.rand(2, 3, 768)       # (batch=2, num_tokens=3, emb_dim=768)
out = ffn(x)

print("Input shape: ", x.shape)
print("Output shape:", out.shape)   # should be (2, 3, 768)


# ---------------------------------------------------------
# 5. Inspect the layers
# ---------------------------------------------------------
print("\nffn.layers:\n", ffn.layers)
print("\nffn.layers[0].weight.shape:", ffn.layers[0].weight.shape)  # (3072, 768)