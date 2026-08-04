import os
import json
import shutil
import faiss
import numpy as np

# =====================================================
# CONFIGURATION
# =====================================================

EMBEDDINGS_FOLDER = "embeddings"
VECTOR_DB_FOLDER = "vector_db"

EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_FOLDER, "embeddings.npy")
METADATA_FILE = os.path.join(EMBEDDINGS_FOLDER, "metadata.json")

INDEX_FILE = os.path.join(VECTOR_DB_FOLDER, "faiss_index.bin")
OUTPUT_METADATA = os.path.join(VECTOR_DB_FOLDER, "metadata.json")

os.makedirs(VECTOR_DB_FOLDER, exist_ok=True)

# =====================================================
# LOAD EMBEDDINGS
# =====================================================

print("=" * 60)
print("Loading embeddings...")

embeddings = np.load(EMBEDDINGS_FILE)

print(f"Loaded {len(embeddings)} embeddings")

dimension = embeddings.shape[1]

print(f"Embedding Dimension : {dimension}")

print("=" * 60)

# =====================================================
# CREATE FAISS INDEX
# =====================================================

print("\nCreating FAISS Index...")

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print("FAISS Index Created!")

# =====================================================
# SAVE INDEX
# =====================================================

faiss.write_index(index, INDEX_FILE)

print("Index Saved!")

# =====================================================
# COPY METADATA
# =====================================================

shutil.copy(METADATA_FILE, OUTPUT_METADATA)

print("Metadata Copied!")

# =====================================================
# SUMMARY
# =====================================================

print("\n" + "=" * 60)
print("FAISS DATABASE CREATED SUCCESSFULLY")
print("=" * 60)

print(f"Vectors Stored : {index.ntotal}")
print(f"Vector Dimension : {dimension}")

print("\nFiles Created:")
print("vector_db/faiss_index.bin")
print("vector_db/metadata.json")

print("=" * 60)