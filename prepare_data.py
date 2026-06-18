import os
from tokenizer import ByteLevelBPETokenizer
import numpy as np
import json


data_path = "./data"
train_file = "TinyStories-train-3B-sample.txt"
train_file_bin = "train.bin"
val_file = "TinyStories-valid.txt"
val_file_bin = "val.bin"
tokenizer_file = "tokenizer.json"

# Load tokenizer
tokenizer = ByteLevelBPETokenizer()
tokenizer.load(tokenizer_file)
print(tokenizer)

# Tokenize train data
with open(os.path.join(data_path, train_file)) as file:
    train_data = file.read()[:10000]
    train_tokenized = tokenizer.encode(train_data, verbose=True)
    np.array(train_tokenized, dtype=np.uint16).tofile(os.path.join(data_path, train_file_bin))

# Tokenize val data
with open(os.path.join(data_path, val_file)) as file:
    val_data = file.read()[:10000]
    val_tokenized = tokenizer.encode(val_data, verbose=True)
    np.array(val_tokenized, dtype=np.uint16).tofile(os.path.join(data_path, val_file_bin))

# Save meta
meta = {
    "dataset": "TinyStories",
    "tokenizer": tokenizer.__class__.__name__,
    "vocab_size": tokenizer.vocab_size,
    "dtype": "uint16",
    "special_tokens": tokenizer.special_tokens,
    "train_tokens": len(train_tokenized),
    "val_tokens": len(val_tokenized),
    "tokenizer_path": tokenizer_file
}
with open("meta.json", "w") as file:
    json.dump(meta, file, indent=4)

# Check data
mmap_array = np.memmap(os.path.join(data_path, train_file_bin), dtype="uint16", mode="r", shape=(100,))
print(tokenizer.decode(mmap_array))