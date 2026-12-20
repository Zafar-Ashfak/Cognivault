
import os
import json
import sys
from pathlib import Path

import logfire
from pymilvus import MilvusClient

from app.config import settings
from app.services.retrieval.embeddings import (
    embed_texts,
    get_embedding_dim
)
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logfire.configure(service_name="cognivault")

PROCESSED_DATA_DIR = "processed_data"

MANIFEST_PATH = (
    Path(PROCESSED_DATA_DIR) / "ingestion_manifest.json"
)


# --------------------------------------------------
# ZILLIZ CLIENT
# --------------------------------------------------

milvus_client = MilvusClient(
    uri=settings.ZILLIZ_CLOUD_URI,
    token=settings.ZILLIZ_CLOUD_TOKEN
)


# --------------------------------------------------
# PREVIOUSLY INDEXED DOCUMENTS
# --------------------------------------------------

ALREADY_INDEXED = {
    "true": [
        "parallel_work_queue.txt",
        "job_management.html",
        "cronjobs.docx",
        "monitor_job.docx",
        "architecture.pptx",
        "pods_autoscale.html",
    ],

    "noisy": [
        "A Novel Hybrid Quicksort Algorithm Vectorized using AVX-512 on Intel Skylake (1704.08579).pdf",
        "A Pattern Language - Alexander.txt",
        "A Tool for the Symbolic Execution of Linux Binaries - PySymemu (Slides).pdf",
        "A Catalogue of Optimizing Transformations (1971-allen-catalog).pdf",
        "A Framework for Building Extensible C++ Class Libraries - 1993.pdf",
    ],
}


# --------------------------------------------------
# INGESTION MANIFEST
# --------------------------------------------------

def load_manifest():
    """Load ingestion progress or initialize known progress."""

    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    manifest = {
        source_type: filenames.copy()
        for source_type, filenames in ALREADY_INDEXED.items()
    }

    save_manifest(manifest)

    logfire.info("Initialized ingestion manifest.")

    return manifest


def save_manifest(manifest):
    """Persist ingestion progress locally."""

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=4
        )


def mark_as_indexed(filename: str, source_type: str):
    """Mark a document as successfully indexed."""

    manifest = load_manifest()

    completed = manifest.setdefault(source_type, [])

    if filename not in completed:
        completed.append(filename)

    save_manifest(manifest)

    logfire.info(f"Manifest updated: {filename}")


# --------------------------------------------------
# ZILLIZ DUPLICATE CHECK
# --------------------------------------------------

def build_source_filter(
    filename: str,
    source_type: str
) -> str:
    """Build a safely escaped Milvus filter expression."""

    return (
        f"source == {json.dumps(filename)} "
        f"and source_type == {json.dumps(source_type)}"
    )


def get_existing_chunks(
    filename: str,
    source_type: str
) -> list[str]:
    """Retrieve existing chunk text for a document from Zilliz."""

    result = milvus_client.query(
        collection_name=settings.ZILLIZ_COLLECTION,
        filter=build_source_filter(filename, source_type),
        output_fields=["text"],
        limit=10000
    )

    # Avoid treating a potentially truncated query as complete.
    if len(result) >= 10000:
        raise RuntimeError(
            f"Query limit reached for {filename}. "
            "Use pagination before processing this document."
        )

    existing_chunks = []

    for record in result:

        if (
            "text" not in record
            or not isinstance(record["text"], str)
        ):
            raise RuntimeError(
                f"Invalid chunk record found for {filename}"
            )

        existing_chunks.append(record["text"])

    return existing_chunks


# --------------------------------------------------
# SAVE PROCESSED DOCUMENT LOCALLY
# --------------------------------------------------

def save_processed_locally(
    data: dict,
    source_type: str,
    filename: str
) -> str:
    """Save parsed chunk metadata as JSON."""

    folder = os.path.join(
        PROCESSED_DATA_DIR,
        source_type
    )

    os.makedirs(folder, exist_ok=True)

    dest = os.path.join(
        folder,
        f"{filename}.json"
    )

    with open(dest, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

    return dest


# --------------------------------------------------
# PROCESS INDIVIDUAL FILE
# --------------------------------------------------

def process_file(
    file_path: str,
    filename: str,
    source_type: str
):
    """Parse -> Chunk -> Save -> Embed -> Check -> Index."""

    with logfire.span(
        "Processing File",
        file=filename,
        source=source_type
    ):

        try:

            # 1. Extract text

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
                logfire.warning(
                    f"Unsupported file type: {filename}"
                )
                return False

            if not full_text or not full_text.strip():
                logfire.warning(
                    f"No text extracted from {filename}"
                )
                return False

            # 2. Chunk text

            chunks = chunk_text(full_text)

            if not chunks:
                logfire.warning(
                    f"No chunks generated from {filename}"
                )
                return False

            logfire.info(
                f"Generated {len(chunks)} chunks from {filename}"
            )

            # 3. Save processed metadata locally

            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks
            }

            local_path = save_processed_locally(
                processed_data,
                source_type,
                filename
            )

            logfire.info(
                f"Saved processed data -> {local_path}"
            )

            # 4. Generate embeddings

            with logfire.span("Vectorizing & Indexing"):

                embeddings = embed_texts(chunks)

                if len(chunks) != len(embeddings):
                    raise ValueError(
                        f"Chunk/embedding count mismatch: "
                        f"{len(chunks)} chunks, "
                        f"{len(embeddings)} embeddings"
                    )

                expected_dim = get_embedding_dim()

                if any(
                    len(vector) != expected_dim
                    for vector in embeddings
                ):
                    raise ValueError(
                        f"Embedding dimension mismatch. "
                        f"Expected {expected_dim}"
                    )

                # 5. Prepare Milvus records

                records = [
                    {
                        "vector": vector,
                        "text": chunk,
                        "source": filename,
                        "source_type": source_type
                    }
                    for chunk, vector in zip(chunks, embeddings)
                ]

                expected_count = len(records)

                # 6. Check existing records

                existing_chunks = get_existing_chunks(
                    filename,
                    source_type
                )

                # Compare contents, including repeated chunks.
                # Sorting avoids depending on query return order.

                if sorted(existing_chunks) == sorted(chunks):

                    logfire.info(
                        f"Document already indexed correctly: "
                        f"{filename}. Skipping insertion."
                    )

                    mark_as_indexed(
                        filename,
                        source_type
                    )

                    return True

                # 7. Remove incomplete or outdated records

                if existing_chunks:

                    logfire.warning(
                        f"Existing chunks differ for {filename}. "
                        "Removing old records before reindexing."
                    )

                    milvus_client.delete(
                        collection_name=settings.ZILLIZ_COLLECTION,
                        filter=build_source_filter(
                            filename,
                            source_type
                        )
                    )

                # 8. Insert records into Zilliz

                result = milvus_client.insert(
                    collection_name=settings.ZILLIZ_COLLECTION,
                    data=records
                )

                inserted_count = result.get(
                    "insert_count",
                    0
                )

                if inserted_count != expected_count:
                    raise RuntimeError(
                        f"Insertion count mismatch for {filename}: "
                        f"expected {expected_count}, "
                        f"inserted {inserted_count}"
                    )

                # 9. Verify inserted records

                verified_chunks = get_existing_chunks(
                    filename,
                    source_type
                )

                if sorted(verified_chunks) != sorted(chunks):
                    raise RuntimeError(
                        f"Post-insertion verification failed "
                        f"for {filename}"
                    )

                logfire.info(
                    f"Successfully indexed and verified "
                    f"{len(verified_chunks)} chunks from {filename}"
                )

                # 10. Update manifest

                mark_as_indexed(
                    filename,
                    source_type
                )

                return True

        except Exception as e:

            logfire.error(
                f"Failed to process {filename}: {e}"
            )

            raise


# --------------------------------------------------
# PROCESS DIRECTORY
# --------------------------------------------------

def process_directory(
    dir_path: str,
    source_type: str
):
    """Process documents not already indexed."""

    with logfire.span(
        "Scanning Directory",
        path=dir_path,
        source=source_type
    ):

        files = sorted([
            f
            for f in os.listdir(dir_path)
            if os.path.isfile(
                os.path.join(dir_path, f)
            )
        ])

        manifest = load_manifest()

        completed = set(
            manifest.get(source_type, [])
        )

        pending_files = [
            filename
            for filename in files
            if filename not in completed
        ]

        logfire.info(
            f"Found {len(files)} files. "
            f"Already indexed: {len(completed)}. "
            f"Pending: {len(pending_files)}."
        )

        failed_files = []
        successful_count = 0

        for filename in pending_files:

            file_path = os.path.join(
                dir_path,
                filename
            )

            try:

                success = process_file(
                    file_path,
                    filename,
                    source_type
                )

                if success:
                    successful_count += 1
                else:
                    failed_files.append(filename)

            except Exception as e:

                failed_files.append(filename)

                logfire.error(
                    f"Skipping failed file {filename}: {e}"
                )

                continue

        logfire.info(
            f"Directory processing completed. "
            f"Already indexed: {len(completed)}. "
            f"Newly indexed: {successful_count}. "
            f"Failed: {len(failed_files)}."
        )

        if failed_files:
            logfire.warning(
                f"Failed documents: {failed_files}"
            )


# --------------------------------------------------
# UNIVERSAL INGESTION
# --------------------------------------------------

def run_universal_ingestion(
    base_dir: str,
    explicit_source_type: str = None,
    wipe: bool = False
):
    """
    Scan base_dir, map sub-folders to source types,
    and ingest documents.

    WARNING: wipe=True drops the existing collection.
    """

    with logfire.span(
        "Universal Ingestion Started",
        base_directory=base_dir
    ):

        collection = settings.ZILLIZ_COLLECTION

        # 1. Wipe collection only when explicitly requested

        if wipe:

            with logfire.span("Wiping Collection"):

                if milvus_client.has_collection(collection):
                    milvus_client.drop_collection(collection)

                    logfire.warning(
                        f"Collection '{collection}' dropped."
                    )

                save_manifest({})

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
                f"({dim}-dim, COSINE)."
            )

        # 3. Find subdirectories

        subdirs = [
            d
            for d in os.listdir(base_dir)
            if os.path.isdir(
                os.path.join(base_dir, d)
            )
        ]

        # 4. Process a directory without subdirectories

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
                f"Processing '{base_dir}' "
                f"as source type '{source_type}'."
            )

            process_directory(
                base_dir,
                source_type
            )

        # 5. Process subdirectories

        else:

            for subdir in sorted(subdirs):

                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )

                process_directory(
                    os.path.join(base_dir, subdir),
                    source_type
                )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    # Usage:
    # python -m app.ingestion.processor DATA
    # python -m app.ingestion.processor DATA/true_data true
    # python -m app.ingestion.processor DATA/noisy_data noisy
    # Never use --wipe unless you intend to delete the collection.

    wipe_requested = "--wipe" in sys.argv

    clean_args = [
        arg
        for arg in sys.argv
        if arg != "--wipe"
    ]

    target_dir = (
        clean_args[1]
        if len(clean_args) > 1
        else "DATA"
    )

    explicit_type = (
        clean_args[2]
        if len(clean_args) > 2
        else None
    )

    if not os.path.exists(target_dir):
        print(
            f"Error: path '{target_dir}' does not exist."
        )
        sys.exit(1)

    if not os.path.isdir(target_dir):
        print(
            f"Error: '{target_dir}' is not a directory."
        )
        sys.exit(1)

    if wipe_requested:
        confirmation = input(
            "WARNING: This will delete the existing Zilliz "
            "collection. Type DELETE to confirm: "
        )

        if confirmation != "DELETE":
            print("Wipe cancelled.")
            sys.exit(0)

    run_universal_ingestion(
        target_dir,
        explicit_source_type=explicit_type,
        wipe=wipe_requested
    )

    logfire.info("Ingestion job completed.")
