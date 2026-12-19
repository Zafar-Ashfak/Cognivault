import os
import json
import logfire

from pymilvus import MilvusClient

from app.config import settings
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text

logfire.configure(service_name="cognivault")

# Local folder for processed document metadata
PROCESSED_DATA_DIR = "processed_data"

# Initialize Zilliz Cloud client
milvus_client = MilvusClient(
    uri=settings.ZILLIZ_CLOUD_URI,
    token=settings.ZILLIZ_CLOUD_TOKEN
)


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/"""

    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)

    dest = os.path.join(folder, f"{filename}.json")

    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return dest


def process_file(file_path: str, filename: str, source_type: str):
    """Parse -> Chunk -> Save locally -> Embed -> Index in Zilliz."""

    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. Extract text based on file extension
            ext = filename.lower().rsplit(".", 1)[-1]

            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office
                full_text = parse_office(file_path)
            else:
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} - skipping.")
                return

            # 2. Chunk text
            chunks = chunk_text(full_text)

            if not chunks:
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks
            }

            local_path = save_processed_locally(
                processed_data, source_type, filename
            )

            logfire.info(f"Saved processed data -> {local_path}")

            # 4. Generate embeddings and index in Zilliz
            with logfire.span("Vectorizing & Indexing"):

                embeddings = embed_texts(chunks)

                if len(chunks) != len(embeddings):
                    raise ValueError(
                        f"Chunk/embedding count mismatch: "
                        f"{len(chunks)} chunks, {len(embeddings)} embeddings"
                    )

                expected_dim = get_embedding_dim()

                if any(len(vector) != expected_dim for vector in embeddings):
                    raise ValueError(
                        f"Embedding dimension mismatch. "
                        f"Expected {expected_dim}"
                    )

                # Milvus automatically generates primary IDs
                records = [
                    {
                        "vector": vector,
                        "text": chunk,
                        "source": filename,
                        "source_type": source_type
                    }
                    for chunk, vector in zip(chunks, embeddings)
                ]

                result = milvus_client.insert(
                    collection_name=settings.ZILLIZ_COLLECTION,
                    data=records
                )

                logfire.info(
                    f"Indexed {result.get('insert_count', len(records))} "
                    f"points to Zilliz from {filename}"
                )

        except Exception as e:
            logfire.error(f"Failed to process {filename}: {e}")
            raise


def process_directory(dir_path: str, source_type: str):
    """Process every file in a directory."""

    with logfire.span(
            "Scanning Directory",
            path=dir_path,
            source=source_type
    ):
        files = [
            f for f in os.listdir(dir_path)
            if os.path.isfile(os.path.join(dir_path, f))
        ]

        logfire.info(f"Found {len(files)} files in {dir_path}")

        for filename in files:
            process_file(
                os.path.join(dir_path, filename),
                filename,
                source_type
            )


def run_universal_ingestion(
        base_dir: str,
        explicit_source_type: str,
        wipe: bool = False
):
    """
    Scan base_dir, map sub-folders to source types,
    and ingest all documents.

    Pass wipe=True to drop and recreate the Zilliz collection.
    """

    with logfire.span(
            "Universal Ingestion Started",
            base_directory=base_dir
    ):

        collection = settings.ZILLIZ_COLLECTION

        # 1. Wipe collection if requested
        if wipe:
            with logfire.span("Wiping Collection"):
                if milvus_client.has_collection(collection):
                    milvus_client.drop_collection(collection)

                    logfire.info(f"Collection '{collection}' dropped")

        # 2. Create collection if it doesn't exist
        if not milvus_client.has_collection(collection):
            dim = get_embedding_dim()

            milvus_client.create_collection(
                collection_name=collection,
                dimension=dim,
                metric_type="COSINE",
                auto_id=True,
                enable_dynamic_field=True
            )

            logfire.info(
                f"Created Zilliz collection '{collection}' "
                f"({dim}-dim, COSINE)"
            )

        # 3. Route to sub-folders or process the whole directory
        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
        ]

        if not subdirs:

            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(
                    os.path.normpath(base_dir)
                ).lower()

                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )

            logfire.info(
                f"No sub-folders found - processing "
                f"'{base_dir}' as '{source_type}'"
            )

            process_directory(base_dir, source_type)

        else:

            for subdir in subdirs:
                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )

                process_directory(
                    os.path.join(base_dir, subdir),
                    source_type
                )
