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

# ------------------------------------------------------------------
# Query = 2nd input token (index 1)
# ------------------------------------------------------------------
query = inputs[1]  # "journey"

# ------------------------------------------------------------------
# Attention scores (dot product of query with each token)
# ------------------------------------------------------------------
attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)

# Softmax → attention weights
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)

# ------------------------------------------------------------------
# Compute context vector as weighted sum of all input tokens
# ------------------------------------------------------------------
context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i

print("Context vector for x^2:\n", context_vec_2)
# tensor([0.4419, 0.6515, 0.5683])

print("\n" + "=" * 50)

# ------------------------------------------------------------------
# Inspect each token and its attention weight
# ------------------------------------------------------------------
for i, x_i in enumerate(inputs):
    print(f"{attn_weights_2[i]:.4f} ---> {inputs[i]}")