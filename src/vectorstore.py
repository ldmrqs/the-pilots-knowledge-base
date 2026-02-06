import chromadb

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(name="pilots_knowledge_base")


def add_documents(ids: list[str], texts: list[str], embeddings: list[list[float]]):
    collection.add(ids=ids, documents=texts, embeddings=embeddings)
    print(f"Added {len(ids)} documents to the collection.")


def query_similar(query_embedding: list[float], n_results: int = 3):
    print(f"Querying for top {n_results} similar chunks...")
    results = collection.query(query_embeddings=[query_embedding], n_results=n_results)
    return results