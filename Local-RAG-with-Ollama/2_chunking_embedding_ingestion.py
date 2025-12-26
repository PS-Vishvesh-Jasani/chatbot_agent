import ollama
import numpy as np
import faiss

EMBED_MODEL = "nomic-embed-text"  # stable embedding model
DATA_FILE = "data.txt"
DB_PATH = "faiss_index.bin"


def get_embedding(text: str) -> np.ndarray:
    res = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    emb = np.array(res["embedding"], dtype="float32")
    return emb


def load_chunks():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = f.read()

    chunks = []
    chunk_size = 500

    for i in range(0, len(data), chunk_size):
        chunk = data[i:i+chunk_size].strip()
        if chunk:
            chunks.append(chunk)

    return chunks


def build_faiss_index(chunks):

    print(f"Generating {len(chunks)} embeddings…")

    embeddings = []
    for c in chunks:
        emb = get_embedding(c)
        embeddings.append(emb)

    embeddings = np.vstack(embeddings).astype("float32")

    dim = embeddings.shape[1]
    print("Embedding dimension:", dim)

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, DB_PATH)
    print("Saved FAISS DB →", DB_PATH)

    return index


if __name__ == "__main__":
    chunks = load_chunks()
    build_faiss_index(chunks)
    print("DONE")
