import json
import time
import faiss
import numpy as np
from google import genai
from google.genai import errors
from sentence_transformers import SentenceTransformer

from config import GEMINI_API_KEY

# =====================================================
# CONFIGURE GEMINI
# =====================================================

client = genai.Client(api_key="AQ.Ab8RN6I6PcwfipcYfRWgqnAbe08nZJmvEGZ2-RaM_2fqP9aTtA")

MODEL_NAME = "gemini-flash-latest"

# =====================================================
# CONFIGURATION
# =====================================================

INDEX_PATH = "vector_db/faiss_index.bin"
METADATA_PATH = "vector_db/metadata.json"

TOP_K = 5

# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("=" * 60)
print("Loading embedding model...")

embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")

print("Embedding model loaded!")

# =====================================================
# LOAD FAISS INDEX
# =====================================================

print("Loading FAISS index...")

index = faiss.read_index(INDEX_PATH)

print(f"Loaded {index.ntotal} vectors")

# =====================================================
# LOAD METADATA
# =====================================================

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"Loaded {len(metadata)} metadata entries")

print("=" * 60)

# =====================================================
# CHAT LOOP
# =====================================================

while True:

    question = input("\nAsk your question (type 'exit' to quit): ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    # =================================================
    # EMBED QUESTION
    # =================================================

    query_embedding = embed_model.encode(
        [question],
        normalize_embeddings=True
    )

    # =================================================
    # SEARCH FAISS
    # =================================================
 
    scores, indices = index.search(query_embedding, TOP_K)

    # =================================================
    # BUILD CONTEXT
    # =================================================

    context = ""

    print("\nRetrieved Chunks:\n")

    for rank, idx in enumerate(indices[0]):

        if idx == -1:
            continue

        item = metadata[idx]

        print("-" * 60)
        print(f"Result {rank + 1}")
        print(f"Score : {scores[0][rank]:.4f}")
        print(f"File  : {item['source_file']}")
        print(f"Chunk : {item['chunk_id']}")
        print("-" * 60)

        context += f"""
Source File: {item['source_file']}
Chunk ID: {item['chunk_id']}

{item['text']}

==================================================
"""

    # =================================================
    # PROMPT
    # =================================================

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the context provided below.

If the answer cannot be found in the context,
reply exactly with:

I couldn't find this information in the uploaded videos.

Context:
{context}

Question:
{question}

Answer:
"""

    # =================================================
    # GEMINI RESPONSE
    # =================================================

    print("\nGenerating answer...\n")

    success = False

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            print("=" * 60)
            print("AI Answer")
            print("=" * 60)

            print(response.text)

            print("=" * 60)

            success = True
            break

        except errors.ServerError:

            print(f"Server busy. Retrying ({attempt+1}/3)...")
            time.sleep(5)

        except Exception as e:

            print("\nError while generating response:")
            print(e)
            break

    if not success:
        print("\nFailed to generate a response after multiple attempts.")