
# Self-attention helps the model gather information from these other words.
# The resulting representation is called the context vector.
import torch

# ------------------------------------------------------------------
# Input embeddings (6 tokens, 3-dim each)
# ------------------------------------------------------------------
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your    (x^1)
     [0.55, 0.37, 0.66],  # journey (x^2)
     [0.57, 0.85, 0.64],  # starts  (x^3)
     [0.22, 0.58, 0.33],  # with    (x^4)
     [0.77, 0.25, 0.10],  # one     (x^5)
     [0.05, 0.80, 0.55]]  # step    (x^6)
)

print("Inputs shape:", inputs.shape)   # torch.Size([6, 3])

# ------------------------------------------------------------------
# 1. Attention scores: every token dotted with every token
#    inputs @ inputs.T  →  shape (6, 6)
# ------------------------------------------------------------------
attn_scores = inputs @ inputs.T
print("\nAttention scores shape:", attn_scores.shape)   # torch.Size([6, 6])
print("Attention scores:\n", attn_scores)

# ------------------------------------------------------------------
# 2. Softmax each ROW → attention weights (rows sum to 1)
# ------------------------------------------------------------------
attn_weights = torch.softmax(attn_scores, dim=1)
print("\nAttention weights shape:", attn_weights.shape)  # torch.Size([6, 6])
print("Attention weights:\n", attn_weights)

# ------------------------------------------------------------------
# 3. Context vectors: weighted sum of all tokens per row
#    attn_weights @ inputs  →  shape (6, 3)
# ------------------------------------------------------------------
all_context_vecs = attn_weights @ inputs
print("\nAll context vectors shape:", all_context_vecs.shape)  # torch.Size([6, 3])
print("All context vectors:\n", all_context_vecs)

# ------------------------------------------------------------------
# Sanity check: row 1 should match the earlier loop-based result
# ------------------------------------------------------------------
print("\nContext vector for x^2 (row 1):\n", all_context_vecs[1])
# tensor([0.4419, 0.6515, 0.5683])