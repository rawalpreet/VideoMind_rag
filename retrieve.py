import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ===============================
# CONFIGURATION
# ===============================

INDEX_PATH = "vector_db/faiss_index.bin"
METADATA_PATH = "vector_db/metadata.json"

TOP_K = 5

# ===============================
# LOAD MODEL
# ===============================

print("Loading embedding model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

print("Model Loaded!")

# ===============================
# LOAD FAISS
# ===============================

print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

print(f"Vectors in index : {index.ntotal}")

# ===============================
# LOAD METADATA
# ===============================

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"Metadata loaded : {len(metadata)} chunks")

print("=" * 60)

# ===============================
# SEARCH LOOP
# ===============================

while True:

    query = input("\nAsk your question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    # Convert question to embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    # Search
    scores, indices = index.search(query_embedding, TOP_K)

    print("\nTop Results\n")
    print("=" * 60)

    for rank, idx in enumerate(indices[0]):

        item = metadata[idx]

        print(f"\nResult {rank+1}")
        print("-" * 60)

        print("Score :", round(float(scores[0][rank]), 4))
        print("File :", item["source_file"])
        print("Chunk :", item["chunk_id"])

        print("\nText:\n")
        print(item["text"])

        print("-" * 60)