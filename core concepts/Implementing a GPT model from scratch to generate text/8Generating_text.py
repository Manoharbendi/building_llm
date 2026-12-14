import torch
import torch.nn as nn
import tiktoken

# =========================================================
# 1. Dependencies (GELU, LayerNorm, FeedForward, MultiHeadAttention)
# =========================================================

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var  = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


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


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout,
                 num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout  = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        queries = self.W_query(x)
        keys    = self.W_key(x)
        values  = self.W_value(x)

        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys    = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values  = values.view(b, num_tokens, self.num_heads, self.head_dim)

        queries = queries.transpose(1, 2)
        keys    = keys.transpose(1, 2)
        values  = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5,
            dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        context_vec = context_vec.transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Attention sub-block with residual
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        # Feed-forward sub-block with residual
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


# =========================================================
# 2. GPT config
# =========================================================
GPT_CONFIG_124M = {
    "vocab_size": 50257,      # GPT-2 vocabulary size
    "context_length": 1024,   # max sequence length
    "emb_dim": 768,           # embedding dimension
    "n_heads": 12,            # attention heads per block
    "n_layers": 12,           # transformer blocks
    "drop_rate": 0.1,         # dropout probability
    "qkv_bias": False,        # bias in Q/K/V projections
}


# =========================================================
# 3. GPTModel
# =========================================================
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape

        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits


# =========================================================
# 4. Simple greedy text generation
# =========================================================
def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    Greedy next-token generation.

    Args:
        model:          the GPT model
        idx:            (batch, n_tokens) tensor of token IDs
        max_new_tokens: how many tokens to generate
        context_size:   max context length the model supports

    Returns:
        idx: (batch, n_tokens + max_new_tokens) tensor
    """
    for _ in range(max_new_tokens):
        # Crop to the last `context_size` tokens
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)          # (batch, n_tokens, vocab_size)

        # Only care about the logits for the LAST token
        logits = logits[:, -1, :]             # (batch, vocab_size)

        # Convert to probabilities
        probas = torch.softmax(logits, dim=-1)

        # Greedy: pick the most likely token
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # (batch, 1)

        # Append to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


# =========================================================
# 5. Encode a prompt
# =========================================================
torch.manual_seed(123)

tokenizer = tiktoken.get_encoding("gpt2")

start_context = "Hello, I am"
encoded = tokenizer.encode(start_context)

print("encoded:", encoded)                                    # [15496, 11, 314, 716]

encoded_tensor = torch.tensor(encoded).unsqueeze(0)           # (1, 4)
print("encoded_tensor.shape:", encoded_tensor.shape)
print("encoded_tensor:\n", encoded_tensor)
print()


# =========================================================
# 6. Build model + generate
# =========================================================
torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()                                  # disable dropout → deterministic output

context_size = GPT_CONFIG_124M["context_length"]

out = generate_text_simple(
    model=model,
    idx=encoded_tensor,
    max_new_tokens=6,
    context_size=context_size,
)

print("out:\n", out)
print("out.shape:", out.shape)
print()


# =========================================================
# 7. Decode back to text
# =========================================================
print("token IDs:", out.squeeze(0).tolist())
print("decoded text:", tokenizer.decode(out.squeeze(0).tolist()))