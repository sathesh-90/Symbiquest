"""
Document ingestion: validate -> store -> extract/chunk -> embed -> index.

Used by the upload page, the REST API and the `ingest_document` management command,
so all three apply the same validation and the same failure handling.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

from django.conf import settings
from django.core.files.base import ContentFile
from django.db import DatabaseError, close_old_connections, transaction
from django.utils import timezone

from assistant.llm import LLMError, get_llm

from . import processing, vectorstore
from .models import Document, DocumentChunk

logger = logging.getLogger("suchitra")

_MAGIC = {"pdf": b"%PDF", "docx": b"PK\x03\x04"}


class DocumentRejected(Exception):
    """Validation failure; the message is safe to show to the uploader."""


def validate_upload(name: str, data: bytes) -> str:
    file_type = processing.file_type_for(name)
    if file_type not in processing.SUPPORTED_TYPES:
        allowed = ", ".join(sorted(processing.SUPPORTED_TYPES))
        raise DocumentRejected(f"Unsupported file type. Allowed: {allowed}.")
    if not data:
        raise DocumentRejected("The file is empty.")
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise DocumentRejected(f"The file is larger than {settings.MAX_UPLOAD_MB} MB.")
    magic = _MAGIC.get(file_type)
    if magic and not data.startswith(magic):
        raise DocumentRejected("The file's contents do not match its extension.")
    if file_type in {"txt", "md"} and b"\x00" in data[:4096]:
        raise DocumentRejected("The text file appears to be binary.")
    return file_type


def create_document(*, name: str, data: bytes, title: str = "", visibility: str = Document.Visibility.ALL,
                    uploaded_by=None) -> Document:
    file_type = validate_upload(name, data)
    digest = hashlib.sha256(data).hexdigest()
    existing = Document.objects.filter(sha256=digest).first()
    if existing:
        raise DocumentRejected(f"This file has already been uploaded as “{existing.title}”.")
    document = Document(
        title=(title or name.rsplit(".", 1)[0]).strip()[:255],
        original_name=name[:255],
        file_type=file_type,
        file_size=len(data),
        sha256=digest,
        visibility=visibility,
        uploaded_by=uploaded_by,
    )
    document.file.save(name, ContentFile(data), save=False)
    document.save()
    return document


# Documents queued or being indexed by THIS process. Indexing runs one document at a time:
# the embedding model's working memory must fit a small (512 MB) instance alongside the web
# server, so two documents are never embedded at once; later ones wait their turn as "pending".
_active: set[int] = set()
_active_lock = threading.Lock()
_index_lock = threading.Lock()
_process_started = timezone.now()


def is_active_here(document_id: int) -> bool:
    with _active_lock:
        return document_id in _active


def schedule_processing(document: Document) -> bool:
    """Index in a background thread (web requests) or inline (tests, CLI).

    Returns False if this process is already indexing the document (nothing new is started).
    """
    with _active_lock:
        if document.pk in _active:
            return False
        _active.add(document.pk)
    Document.objects.filter(pk=document.pk).update(
        status=Document.Status.PENDING, progress_done=0, progress_total=0, updated_at=timezone.now()
    )

    def run() -> None:
        try:
            with _index_lock:
                process_document(document.pk)
        except Document.DoesNotExist:
            pass  # deleted while waiting
        except Exception:  # noqa: BLE001 - process_document handles its own errors; never kill the server
            logger.exception("Indexing thread for document %s crashed", document.pk)
        finally:
            with _active_lock:
                _active.discard(document.pk)
            close_old_connections()

    if not settings.DOCUMENT_PROCESSING_ASYNC:
        run()
        return True
    transaction.on_commit(lambda: threading.Thread(target=run, daemon=True, name=f"ingest-{document.pk}").start())
    return True


def resume_interrupted() -> list[int]:
    """Restart indexing that a previous server process started but never finished.

    Hosted instances restart without warning (deploys, out-of-memory, free-plan sleep), and a
    background thread dies with its process, leaving the document "processing" forever. A busy
    document this process isn't working on, last touched before this process started (or silent
    for longer than Document.STALE_AFTER), is orphaned: schedule it again. Safe to call often.
    """
    stale_before = timezone.now() - Document.STALE_AFTER
    resumed = []
    busy = Document.objects.filter(status__in=[Document.Status.PENDING, Document.Status.PROCESSING])
    for document in busy:
        if is_active_here(document.pk):
            continue
        if document.updated_at < _process_started or document.updated_at < stale_before:
            logger.warning("Resuming interrupted indexing of document %s (%s)", document.pk, document.title)
            if schedule_processing(document):
                resumed.append(document.pk)
    return resumed


EMBED_BATCH = 4  # small batches keep memory low and give frequent progress updates


def _progress(document_id: int, done: int, total: int) -> None:
    """Record progress; the timestamp doubles as a heartbeat (see Document.is_stuck).

    Best effort: a progress write that fails (e.g. SQLite busy with another write) must not
    abort the indexing itself; the next batch reports again.
    """
    try:
        Document.objects.filter(pk=document_id).update(progress_done=done, progress_total=total,
                                                       updated_at=timezone.now())
    except DatabaseError:
        logger.warning("Could not record indexing progress of document %s; continuing", document_id)


def _read_source(document: Document) -> bytes:
    """The uploaded file. Hosts without a persistent disk lose it on restart: put back the copy
    bundled in data/ when there is one, otherwise explain what to do."""
    if not (document.file and document.file.storage.exists(document.file.name)):
        if not restore_from_bundle(document):
            raise processing.ExtractionError(
                "The original file is no longer on the server (its disk is cleared when it restarts). "
                "Delete this document and upload the file again."
            )
    with document.file.open("rb") as handle:
        return handle.read()


def bundled_files() -> dict[str, Path]:
    """Files shipped in data/, by SHA-256."""
    folder = settings.BASE_DIR / "data"
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in folder.glob("*") if p.is_file()}


def restore_from_bundle(document: Document, bundled: dict | None = None) -> bool:
    source = (bundled if bundled is not None else bundled_files()).get(document.sha256)
    if source is None or not document.file:
        return False
    document.file.storage.save(document.file.name, ContentFile(source.read_bytes()))
    logger.info("Restored the file of document %s from %s", document.pk, source.name)
    return True


def process_document(document_id: int) -> Document:
    """Extract, chunk and embed a document, then swap the new index in atomically.

    The slow part (embedding) runs before anything is replaced, so while a document is
    re-indexed its previous index keeps answering questions, and if re-indexing fails
    that previous index is kept.
    """
    document = Document.objects.get(pk=document_id)
    had_index = bool(document.embedding_model) and document.chunk_count > 0
    document.status = Document.Status.PROCESSING
    document.error_message = ""
    document.progress_done = document.progress_total = 0
    document.save(update_fields=["status", "error_message", "progress_done", "progress_total", "updated_at"])
    logger.info("Indexing document %s (%s)", document.pk, document.title)
    store = None
    swapping = False
    try:
        llm = get_llm()
        store = vectorstore.get_vector_store()
        data = _read_source(document)
        result, chunk_data = processing.build_chunks(data, document.file_type, document.title)
        del data
        total = len(chunk_data)
        _progress(document.pk, 0, total)
        new_chunks = [DocumentChunk(document=document, index=i, **vars(c)) for i, c in enumerate(chunk_data)]
        embeddings: list[list[float]] = []
        for start in range(0, total, EMBED_BATCH):
            embeddings.extend(llm.embed([c.embedding_text for c in new_chunks[start : start + EMBED_BATCH]]))
            _progress(document.pk, len(embeddings), total)
        if len(embeddings) != total:
            raise LLMError(f"The embedding model returned {len(embeddings)} vectors for {total} chunks.")
        swapping = True
        with transaction.atomic():
            # Lock the row: if a restarted server resumed this document while an older process
            # was still finishing it, the two swaps run one after the other, never interleaved.
            if not Document.objects.select_for_update().filter(pk=document.pk).exists():
                raise Document.DoesNotExist  # deleted while indexing: nothing to save
            document.chunks.all().delete()
            store.delete_document(document.pk)
            chunks = DocumentChunk.objects.bulk_create(new_chunks)
            store.upsert([c.vector_id for c in chunks], embeddings, document.pk)
    except Document.DoesNotExist:
        logger.info("Document %s was deleted while it was being indexed", document_id)
        raise
    except (processing.ExtractionError, LLMError) as exc:
        return _fail(document, str(exc), store, keep_previous=had_index and not swapping)
    except Exception:  # noqa: BLE001 - never leave a document stuck in "processing"
        logger.exception("Unexpected error processing document %s", document.pk)
        return _fail(document, "Unexpected error while processing the document.", store,
                     keep_previous=had_index and not swapping)

    document.status = Document.Status.READY
    document.page_count = result.page_count
    document.chunk_count = len(chunks)
    document.progress_done = document.progress_total = len(chunks)
    document.used_ocr = result.used_ocr
    document.embedding_model = llm.embedding_signature
    document.processed_at = timezone.now()
    document.save(update_fields=["status", "page_count", "chunk_count", "progress_done", "progress_total",
                                 "used_ocr", "embedding_model", "processed_at", "updated_at"])
    logger.info("Indexed document %s: %s pages, %s chunks", document.pk, result.page_count, len(chunks))
    return document


def embed_existing_chunks(document: Document, store, llm, using: str = "default", batch: int = 64) -> int:
    """(Re)build a document's vectors from its existing chunks, without re-chunking.

    Chunk ids stay the same, so citations saved in old chat messages remain valid.
    """
    chunks = list(DocumentChunk.objects.using(using).filter(document_id=document.pk).order_by("index"))
    store.delete_document(document.pk)
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        store.upsert([c.vector_id for c in part], llm.embed([c.embedding_text for c in part]), document.pk)
    Document.objects.using(using).filter(pk=document.pk).update(embedding_model=llm.embedding_signature)
    return len(chunks)


def _fail(document: Document, message: str, store, keep_previous: bool = False) -> Document:
    if keep_previous:
        # Re-indexing failed before the live index was touched: keep answering from it.
        document.status = Document.Status.READY
        document.error_message = f"Re-index failed: {message} The previous index is still in use."[:500]
        document.progress_done = document.progress_total = 0
        document.save(update_fields=["status", "error_message", "progress_done", "progress_total", "updated_at"])
        logger.warning("Re-index of document %s failed, previous index kept: %s", document.pk, message)
        return document
    try:
        if store is not None:
            store.delete_document(document.pk)  # drop any vectors written before the failure
    except Exception:  # noqa: BLE001
        logger.exception("Could not clean vectors for failed document %s", document.pk)
    document.chunks.all().delete()  # chunks without vectors must not be searchable
    document.status = Document.Status.FAILED
    document.error_message = message[:500]
    document.chunk_count = 0
    document.embedding_model = ""
    document.progress_done = document.progress_total = 0
    document.save(update_fields=["status", "error_message", "chunk_count", "embedding_model",
                                 "progress_done", "progress_total", "updated_at"])
    logger.warning("Document %s failed: %s", document.pk, message)
    return document
