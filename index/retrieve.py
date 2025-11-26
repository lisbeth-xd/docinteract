import sys
import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

client = chromadb.PersistentClient(path="chromadb_data")
collection = client.get_collection("pdf_chunks")

def retrieve(query, top_k=5):
    # Get all documents stored
    data = collection.get(include=["documents", "metadatas"])
    docs = data["documents"]
    metas = data["metadatas"]

    # Compute tf-idf with query + docs
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(docs + [query])
    vectors = tfidf_matrix.toarray()

    query_vec = vectors[-1]
    doc_vecs = vectors[:-1]

    sims = cosine_similarity([query_vec], doc_vecs)[0]
    top_idx = sims.argsort()[::-1][:top_k]

    top_docs = [docs[i] for i in top_idx]
    top_meta = [metas[i] for i in top_idx]

    return top_docs, top_meta


# -------------------------------
# EJECUCIÓN DIRECTA DESDE TERMINAL
# -------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python retrieve.py \"pregunta\"")
        sys.exit(1)

    query = sys.argv[1]
    print(f"\n Pregunta: {query}\n")

    docs, metas = retrieve(query, top_k=5)

    for i, (doc, meta) in enumerate(zip(docs, metas), 1):
        print(f"Result #{i}")
        print(f"Página: {meta['page']} | Chunk: {meta['chunk']}")
        print(f"Texto: {doc[:300]}...")
        print("-" * 50)