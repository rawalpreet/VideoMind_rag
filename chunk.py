import os
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ----------------------------
# Configuration
# ----------------------------

TEXT_FOLDER = "texts"
OUTPUT_FOLDER = "chunks"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ----------------------------
# Text Splitter
# ----------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " ", ""]
)

# ----------------------------
# Get all transcript files
# ----------------------------

text_files = sorted(
    [f for f in os.listdir(TEXT_FOLDER) if f.endswith(".txt")]
)

print(f"\nFound {len(text_files)} transcript(s).\n")

# ----------------------------
# Process each transcript
# ----------------------------

for file_name in text_files:

    print("=" * 60)
    print(f"Processing: {file_name}")

    file_path = os.path.join(TEXT_FOLDER, file_name)

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = text_splitter.split_text(text)

    chunk_data = []

    for i, chunk in enumerate(chunks):

        chunk_data.append({
            "chunk_id": i + 1,
            "source_file": file_name,
            "text": chunk
        })

    output_path = os.path.join(
        OUTPUT_FOLDER,
        file_name.replace(".txt", "_chunks.json")
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunk_data, f, ensure_ascii=False, indent=4)

    print(f"Created {len(chunk_data)} chunks")
    print(f"Saved to {output_path}")

print("\n" + "=" * 60)
print("✅ All transcripts chunked successfully!")
print("=" * 60)