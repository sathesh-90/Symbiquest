import logging
import uuid
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db import models
from django.db.models.signals import post_delete
from django.dispatch import receiver
from django.utils import timezone

logger = logging.getLogger("suchitra")


def document_upload_path(instance: "Document", filename: str) -> str:
    """Store files under a random name; the original name is kept only in the database."""
    return f"documents/{uuid.uuid4().hex}{Path(filename).suffix.lower()}"


class Document(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        PROCESSING = "processing", "Processing"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"

    class Visibility(models.TextChoices):
        ALL = "all", "All signed-in users"
        ADMINS = "admins", "Administrators only"

    title = models.CharField(max_length=255)
    file = models.FileField(upload_to=document_upload_path)
    original_name = models.CharField(max_length=255)
    file_type = models.CharField(max_length=10)
    file_size = models.PositiveBigIntegerField()
    sha256 = models.CharField(max_length=64, unique=True)
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.PENDING, db_index=True)
    error_message = models.CharField(max_length=500, blank=True)
    page_count = models.PositiveIntegerField(null=True, blank=True)
    chunk_count = models.PositiveIntegerField(default=0)
    used_ocr = models.BooleanField(default=False)
    # Which embedding model built this document's vectors; a mismatch means it must be re-indexed.
    embedding_model = models.CharField(max_length=100, blank=True)
    visibility = models.CharField(max_length=10, choices=Visibility.choices, default=Visibility.ALL, db_index=True)
    uploaded_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, on_delete=models.SET_NULL)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    processed_at = models.DateTimeField(null=True, blank=True)
    # Live progress of the current indexing run (chunks embedded out of chunks to embed).
    progress_done = models.PositiveIntegerField(default=0)
    progress_total = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["-created_at"]

    # Indexing touches `updated_at` after every small embedding batch (seconds apart). A busy
    # document silent for this long lost its worker (server restart, out of memory, sleep)
    # and is resumed automatically (services.resume_interrupted).
    STALE_AFTER = timedelta(minutes=3)

    def __str__(self) -> str:
        return self.title

    @property
    def is_busy(self) -> bool:
        return self.status in (self.Status.PENDING, self.Status.PROCESSING)

    @property
    def is_stuck(self) -> bool:
        return self.is_busy and self.updated_at < timezone.now() - self.STALE_AFTER

    @property
    def progress_label(self) -> str:
        """What a busy document is doing right now, for the dashboard."""
        if self.status == self.Status.PENDING:
            return "Waiting to start"
        if self.status != self.Status.PROCESSING:
            return ""
        if not self.progress_total:
            return "Reading and chunking the file"
        if self.progress_done >= self.progress_total:
            return "Saving the index"
        return f"Embedding {self.progress_done} of {self.progress_total} chunks"

    @property
    def progress_percent(self) -> int:
        if not self.progress_total:
            return 0
        return min(100, round(100 * self.progress_done / self.progress_total))

    def status_dict(self) -> dict:
        """Everything the dashboard needs to redraw this document's row."""
        return {
            "id": self.pk,
            "status": self.status,
            "status_label": self.get_status_display(),
            "busy": self.is_busy,
            "progress_label": self.progress_label,
            "progress_percent": self.progress_percent,
            "serving_previous": self.is_busy and bool(self.embedding_model),
            "error_message": self.error_message,
            "page_count": self.page_count,
            "chunk_count": self.chunk_count,
        }

    @classmethod
    def searchable(cls, embedding_signature: str):
        """Documents whose index can answer questions now. A document being re-indexed keeps
        serving its previous index until the new one is swapped in; a new upload has no
        `embedding_model` yet, and a failed one has it cleared, so neither matches."""
        return cls.objects.filter(
            status__in=[cls.Status.READY, cls.Status.PENDING, cls.Status.PROCESSING],
            embedding_model=embedding_signature,
        )

    @staticmethod
    def allowed_visibilities(user) -> list[str]:
        """Which documents a user may receive answers from."""
        if getattr(user, "is_admin_role", False):
            return [Document.Visibility.ALL, Document.Visibility.ADMINS]
        return [Document.Visibility.ALL]


class DocumentChunk(models.Model):
    """One retrievable passage. The text lives here; the vector store only holds the embedding."""

    class Status(models.TextChoices):
        ADOPTED = "adopted", "Adopted policy"
        SUGGESTED = "suggested", "Suggested addition"
        DRAFT = "draft", "Not yet approved"

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    index = models.PositiveIntegerField()
    text = models.TextField()
    policy_title = models.CharField(max_length=255, blank=True)
    policy_number = models.CharField(max_length=100, blank=True)
    department = models.CharField(max_length=150, blank=True)
    section = models.CharField(max_length=255, blank=True)
    page_start = models.PositiveIntegerField(null=True, blank=True)
    page_end = models.PositiveIntegerField(null=True, blank=True)
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.ADOPTED)

    class Meta:
        ordering = ["document", "index"]
        constraints = [models.UniqueConstraint(fields=["document", "index"], name="unique_chunk_index")]

    def __str__(self) -> str:
        return f"{self.document} #{self.index}"

    @property
    def vector_id(self) -> str:
        return f"chunk-{self.pk}"

    @staticmethod
    def pk_from_vector_id(vector_id: str) -> int | None:
        prefix, _, value = vector_id.partition("-")
        return int(value) if prefix == "chunk" and value.isdigit() else None

    @property
    def pages_label(self) -> str:
        if self.page_start is None:
            return ""
        if self.page_end and self.page_end != self.page_start:
            return f"pp. {self.page_start}–{self.page_end}"
        return f"p. {self.page_start}"

    @property
    def embedding_text(self) -> str:
        """Text sent to the embedding model: headings give the vector useful context."""
        return "\n".join(part for part in (self.policy_title, self.section, self.text) if part)

    def citation(self, score: float | None = None, excerpt_chars: int = 320) -> dict:
        excerpt = self.text if len(self.text) <= excerpt_chars else self.text[:excerpt_chars].rsplit(" ", 1)[0] + "…"
        return {
            "chunk_id": self.pk,
            "document": self.document.title,
            "policy_title": self.policy_title,
            "policy_number": self.policy_number,
            "section": self.section,
            "pages": self.pages_label,
            "status": self.status,
            "excerpt": excerpt,
            "score": round(score, 3) if score is not None else None,
        }


class VectorEntry(models.Model):
    """One embedding, for the "database" vector-store backend (used when the app runs on
    PostgreSQL without a persistent disk). `space` is the embedding model's signature:
    vectors from different models are never compared."""

    space = models.CharField(max_length=100)
    vector_id = models.CharField(max_length=64)
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="vectors")
    embedding = models.JSONField()

    class Meta:
        constraints = [models.UniqueConstraint(fields=["space", "vector_id"], name="unique_vector_per_space")]
        indexes = [models.Index(fields=["space"])]

    def __str__(self) -> str:
        return f"{self.space}:{self.vector_id}"


@receiver(post_delete, sender=Document)
def _cleanup_document(sender, instance: Document, **kwargs) -> None:
    """Keep file storage and the vector store consistent however a document is deleted."""
    from . import vectorstore

    try:
        vectorstore.get_vector_store().delete_document(instance.pk)
    except Exception:  # noqa: BLE001 - deletion must not fail because of the index
        logger.exception("Could not remove vectors for document %s", instance.pk)
    if instance.file:
        instance.file.delete(save=False)
