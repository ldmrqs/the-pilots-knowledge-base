from pydantic import BaseModel, Field


class RAGResponse(BaseModel):
    answer: str = Field(description="The answer to the user's question based on retrieved context.")
    source_snippet: str = Field(description="The relevant text snippet that was used to generate the answer.")
    source_chunk_id: str = Field(description="The ID of the chunk from the knowledge base.")
