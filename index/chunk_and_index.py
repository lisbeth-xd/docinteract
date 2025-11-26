import json
import sys
import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer

# --- CHUNKING ---
def chunk_text(text, max_chars=800):
    if not text:
        return []
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    cur = ""

    for p in parts:
        if len(cur) + len(p) + 2 <= max_chars:
            cur = (cur + "\n\n" + p) if cur else p
        else:
            chunks.append(cur)
            cur = p

    if cur:
        chunks.append(cur)

    return chunks


# --- INDEXADO CON CHROMA ---
def index_document(json_path):
    print(f"[index] Procesando documento: {json_path}")

    client = chromadb.PersistentClient(path="chromadb_data")

    collection = client.get_or_create_collection(
        name="pdf_chunks",
        metadata={"hnsw:space": "cosine"}
    )

    with open(json_path, "r", encoding="utf-8") as f:
        doc = json.load(f)

    base_id = doc.get("doc_id", "doc")

    all_chunks = []
    all_ids = []
    all_meta = []

    for page in doc["pages"]:
        pnum = page["page"]
        text = page.get("text", "")

        chunks = chunk_text(text)

        print(f"[index] Página {pnum}: {len(chunks)} chunks")

        for i, c in enumerate(chunks):
            chunk_id = f"{base_id}_p{pnum}_c{i}"
            all_chunks.append(c)
            all_ids.append(chunk_id)
            all_meta.append({"doc_id": base_id, "page": pnum, "chunk": i})

    # TF-IDF embeddings (esto es puramente matemático, sin ML)
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_chunks)
    tfidf_vectors = tfidf_matrix.toarray().tolist()

    # Guardar en Chroma
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        embeddings=tfidf_vectors,
        metadatas=all_meta
    )

    print("[index] Indexación completada con TF-IDF (sin torch, onnx ni OpenAI)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python chunk_and_index.py archivo.json")
        sys.exit(1)

    index_document(sys.argv[1])