# ============================================================
# 1. Download the text file
# ============================================================

import os
import urllib.request

if not os.path.exists('the-verdict.txt'):
    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt"
    )
    file_path = "the-verdict.txt"
    urllib.request.urlretrieve(url, file_path)
    print("File downloaded successfully.")
else:
    print("File already exists.")


# ============================================================
# 2. Load and preprocess the text
# ============================================================

import re

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("Total number of characters:", len(raw_text))
print(raw_text[:99])   # preview first 99 chars

# Split the raw text into tokens using the same regex used later
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)

# Remove whitespace-only tokens and strip the rest
preprocessed = [item.strip() for item in preprocessed if item.strip()]

print("Number of tokens after preprocessing:", len(preprocessed))
print(preprocessed[:30])


# ============================================================
# 3. Build the vocabulary
# ============================================================

all_words = sorted(set(preprocessed))
vocab_size = len(all_words)
print("Vocabulary size:", vocab_size)

vocab = {token: integer for integer, token in enumerate(all_words)}
print(vocab)


# ============================================================
# 4. Tokenizer class (encode / decode)
# ============================================================

class SimpleTokenizerV1:

    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(
            r'([,.:;?_!"()\']|--|\s)', text
        )
        preprocessed = [
            item.strip() for item in preprocessed if item.strip()
        ]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        # Remove spaces before punctuation
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
        return text


# ============================================================
# 5. Try it out
# ============================================================

tokenizer = SimpleTokenizerV1(vocab)

text = """"It's the last he painted, you know,"
           Mrs. Gisburn said with pardonable pride."""

ids = tokenizer.encode(text)
print("Encoded IDs:", ids)


decoded = tokenizer.decode(ids)
print("Decoded text:", decoded)