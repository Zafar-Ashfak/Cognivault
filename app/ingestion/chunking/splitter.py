import logfire


def chunk_text(text: str, chunk_size: int = 1500) -> list[str]:
    """Split text into chunks based on paragraph boundaries."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    with logfire.span("Text Chunking", text_length=len(text)):
        if not text.strip():
            return []

        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            # Split oversized paragraphs into smaller chunks
            if len(paragraph) > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""

                for i in range(0, len(paragraph), chunk_size):
                    chunks.append(paragraph[i:i + chunk_size])

                continue

            if len(current_chunk) + len(paragraph) + 2 <= chunk_size:
                current_chunk += ("\n\n" if current_chunk else "") + paragraph
            else:
                if current_chunk:
                    chunks.append(current_chunk)

                current_chunk = paragraph

        if current_chunk:
            chunks.append(current_chunk)

        logfire.info(f"Generated {len(chunks)} chunks.")

        return chunks
