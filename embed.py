import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch

# =====================================================
# CONFIGURATION
# =====================================================

CHUNK_FOLDER = "chunks"
OUTPUT_FOLDER = "embeddings"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 16

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================================
# DEVICE
# =====================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 60)
print("Device :", device)

if device == "cuda":
    print("GPU :", torch.cuda.get_device_name(0))

print("=" * 60)

# =====================================================
# LOAD MODEL
# =====================================================

print("\nLoading embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)

print("Model Loaded Successfully!\n")

# =====================================================
# LOAD ALL CHUNKS
# =====================================================

all_metadata = []
all_texts = []

chunk_files = sorted(
    [f for f in os.listdir(CHUNK_FOLDER) if f.endswith(".json")]
)

print(f"Found {len(chunk_files)} chunk files.\n")

for chunk_file in chunk_files:

    with open(os.path.join(CHUNK_FOLDER, chunk_file),
              "r",
              encoding="utf-8") as f:

        chunks = json.load(f)

    for chunk in chunks:

        all_texts.append(chunk["text"])

        all_metadata.append({
            "chunk_id": chunk["chunk_id"],
            "source_file": chunk["source_file"],
            "text": chunk["text"]
        })

print(f"Total Chunks : {len(all_texts)}")

# =====================================================
# CREATE EMBEDDINGS
# =====================================================

print("\nGenerating embeddings...\n")

embeddings = model.encode(
    all_texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# =====================================================
# SAVE
# =====================================================

np.save(
    os.path.join(OUTPUT_FOLDER, "embeddings.npy"),
    embeddings
)

with open(
    os.path.join(OUTPUT_FOLDER, "metadata.json"),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        all_metadata,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\n" + "=" * 60)
print("Embeddings Saved Successfully!")
print(f"Total embeddings : {len(embeddings)}")
print("Saved : embeddings/embeddings.npy")
print("Saved : embeddings/metadata.json")
print("=" * 60)