import os
# Point to the folder you just created
os.environ["TIKTOKEN_CACHE_DIR"] = r"C:\building_llm\tiktoken_cache"

import tiktoken
print(tiktoken.__version__)

tokenizer = tiktoken.get_encoding("gpt2")
tokens = tokenizer.encode("hello world")
print(tokens)
print(tokenizer.decode(tokens))