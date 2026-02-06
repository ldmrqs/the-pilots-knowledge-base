from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str
    chunk_text: str


def load_knowledge_base(file_path: str) -> str:
    with open(file_path, "r") as f:
        return f.read()

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks = []
    start = 0
    chunk_counter = 0
    print(f"Chunking text of {len(text)} characters...")

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunk_content = text[start:]
            chunks.append(Chunk(chunk_id=f"chunk_{chunk_counter}", chunk_text=chunk_content.strip()))
            break

        space_index = text.rfind(" ", start, end)
        if space_index != -1:
            actual_end = space_index
        else:
            actual_end = end

        chunk_content = text[start:actual_end]
        chunks.append(Chunk(chunk_id=f"chunk_{chunk_counter}", chunk_text=chunk_content.strip()))
        print(f"  Created chunk_{chunk_counter}: {len(chunk_content)} chars")
        chunk_counter += 1
        start = actual_end - overlap

    print(f"Done! Created {len(chunks)} chunks.")

    return chunks
