import torch
import tiktoken

# Initialize tokenizer (needed for vocab size)
tokenizer = tiktoken.get_encoding("gpt2")

# Input token IDs (example)
inputs_ids = torch.tensor([2, 3, 5, 1])
print("Input IDs:", inputs_ids)

# Vocabulary size and embedding dimension
vocab_size = 6
output_dim = 3

# Optional: set a manual seed for reproducibility
# torch.manual_seed(123)

# Create embedding layer
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

# Look up embedding for a single token
print("Embedding for token 3:\n", embedding_layer(torch.tensor([3])))
# tensor([[-0.4015,  0.9666, -1.1481]], grad_fn=<EmbeddingBackward0>)

# Look up embedding for another single token
print("Embedding for token 2:\n", embedding_layer(torch.tensor([2])))
# tensor([[ 1.2753, -0.2010, -0.1606]], grad_fn=<EmbeddingBackward0>)

# Look up embeddings for the whole sequence at once
print("Embeddings for full input sequence:\n", embedding_layer(inputs_ids))