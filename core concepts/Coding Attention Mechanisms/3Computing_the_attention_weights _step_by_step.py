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
# Query token = 2nd input token (x^2)
# ------------------------------------------------------------------
x_2 = inputs[1]              # "journey"  → shape (3,)

d_in = inputs.shape[1]       # 3
d_out = 2                    # reduced output dim for illustration

# ------------------------------------------------------------------
# Trainable weight matrices: W_query, W_key, W_value
# Each is (d_in, d_out) = (3, 2)
# ------------------------------------------------------------------
torch.manual_seed(123)

W_query = torch.nn.Parameter(torch.rand(d_in, d_out))
W_key   = torch.nn.Parameter(torch.rand(d_in, d_out))
W_value = torch.nn.Parameter(torch.rand(d_in, d_out))

print("W_query:\n", W_query)
print("W_key:\n", W_key)
print("W_value:\n", W_value)

# ------------------------------------------------------------------
# Query for x^2 only
# ------------------------------------------------------------------
query_2 = x_2 @ W_query
print("\nquery_2:", query_2)
# tensor([0.4306, 1.4551], grad_fn=<SqueezeBackward4>)

# ------------------------------------------------------------------
# All keys and values (matrix form) → shapes (6, 2)
# ------------------------------------------------------------------
keys   = inputs @ W_key      # (6,3) @ (3,2) = (6,2)
values = inputs @ W_value    # (6,3) @ (3,2) = (6,2)
print("\nkeys shape:  ", keys.shape)
print("values shape:", values.shape)

# ------------------------------------------------------------------
# Single attention score: query_2 · key_2
# ------------------------------------------------------------------
keys_2 = keys[1]                        # key for x^2, shape (2,)
attn_score_22 = torch.dot(query_2, keys_2)
print("\nattn_score_22:", attn_score_22)
# tensor(1.8524, grad_fn=<DotBackward0>)

# ------------------------------------------------------------------
# All attention scores for query_2 (vector form) → shape (6,)
# ------------------------------------------------------------------
attn_scores_2 = query_2 @ keys.T        # (2,) @ (2,6) = (6,)
print("\nattn_scores_2:", attn_scores_2)
# tensor([1.2705, 1.8524, 1.8111, 1.0795, 0.5577, 1.5440])

# ------------------------------------------------------------------
# Softmax → attention weights
# ------------------------------------------------------------------
d_k = keys.shape[-1]                    # 2
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
print("\nattn_weights_2:", attn_weights_2)

# ------------------------------------------------------------------
# Context vector for query_2 = weighted sum of all values
# ------------------------------------------------------------------
context_vec_2 = attn_weights_2 @ values
print("\ncontext_vec_2:", context_vec_2)
# tensor([0.3061, 0.8210], grad_fn=<SqueezeBackward4>)