from pydantic_ai.embeddings import Embedder

embedder = Embedder('sentence-transformers:all-MiniLM-L6-v2')


async def embed_multiple_chunks(chunks: list[str]) -> list[list[float]]:
    print(f"Embedding {len(chunks)} chunks..")
    result = await embedder.embed_documents(chunks)
    return result.embeddings


async def embed_query(query: str) -> list[float]:
    print(f"Embedding query..")
    result = await embedder.embed_query(query)
    return result.embeddings[0]
