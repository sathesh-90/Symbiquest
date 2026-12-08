from unittest import mock

from datetime import timedelta
from pathlib import Path

from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from accounts.models import User
from assistant.llm import FakeEmbedder, LLMError

from . import processing, services
from .models import Document, DocumentChunk
from .testing import SAMPLE_POLICIES, IsolatedStorageTestCase
from .vectorstore import get_vector_store


class ProcessingTests(SimpleTestCase):
    def chunks(self, text=SAMPLE_POLICIES):
        with override_settings(RAG={"CHUNK_SIZE": 900, "CHUNK_OVERLAP": 150}):
            return processing.build_chunks(text.encode(), "txt", "Booklet")[1]

    def test_splits_into_policies_with_titles_and_numbers(self):
        titles = {(c.policy_title, c.policy_number) for c in self.chunks()}
        self.assertIn(("Student Code of Conduct", "Admin/2024/003"), titles)
        self.assertIn(("Food and Hygiene Policy", "Admin/Operations/F&B/2024/001"), titles)
        self.assertIn(("Foreword and Introduction", ""), titles)

    def test_suggested_sections_are_flagged(self):
        expulsion = next(c for c in self.chunks() if "expulsion" in c.text)
        attendance = next(c for c in self.chunks() if "85%" in c.text)
        self.assertEqual(expulsion.status, "suggested")
        self.assertEqual(attendance.status, "adopted")

    def test_unapproved_policy_is_draft(self):
        maternity = [c for c in self.chunks() if c.policy_title == "Maternity Policy"]
        self.assertTrue(maternity)
        self.assertTrue(all(c.status == "draft" for c in maternity))

    def test_clean_lines_drops_page_numbers_boilerplate_and_merges_bullets(self):
        lines = processing.clean_lines([(1, "Title\n12\n●​\nItem one\nSignature: ________\nDesignation: ____")])
        self.assertEqual([l.text for l in lines], ["Title", "- Item one"])

    def test_nul_bullets_become_bullets_and_never_survive(self):
        """The Purchase Policy's bullets extract as lone NUL bytes; PostgreSQL rejects NUL."""
        lines = processing.clean_lines([(1, "Members:\n\x00\nChairman\n\x00\nPrincipal\nbad\x00text")])
        self.assertEqual([l.text for l in lines], ["Members:", "- Chairman", "- Principal", "badtext"])

    def test_transfer_sanitizer(self):
        from .management.commands.transfer_to_database import sanitize_for_postgres

        records = [{"fields": {"text": "Team:\n\x00\nChairman\n\x00\nHead", "n": 3, "tags": ["a\x00b"]}}]
        cleaned, fixed = sanitize_for_postgres(records)
        self.assertEqual(cleaned[0]["fields"]["text"], "Team:\n- Chairman\n- Head")
        self.assertEqual(cleaned[0]["fields"]["tags"], ["ab"])
        self.assertEqual(cleaned[0]["fields"]["n"], 3)
        self.assertEqual(fixed, 2)

    def test_heading_detection(self):
        self.assertTrue(processing.is_heading("Attendance:", None))
        self.assertTrue(processing.is_heading("Paternity Leave", "The policy ends here."))
        self.assertTrue(processing.is_heading("1. Explicit Consequences for Severe Bullying:", None))
        self.assertFalse(processing.is_heading("Documented by: HR", "Document Details:"))
        self.assertFalse(processing.is_heading("allowed.", None))
        self.assertFalse(processing.is_heading("Next Line", "a wrapped sentence that continues onto the following line"))

    def test_long_sections_are_split_with_overlap(self):
        body = "\n".join(f"Sentence number {i} about the attendance rules." for i in range(60))
        chunks = processing.chunk_policies(processing.split_policies(processing.clean_lines([(1, body)]), "T"), 300, 80)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c.text) <= 360 for c in chunks))
        first_tail = chunks[0].text.splitlines()[-1]
        self.assertIn(first_tail, chunks[1].text)  # overlap carried forward

    def test_empty_text_raises(self):
        with self.assertRaises(processing.ExtractionError):
            processing.build_chunks(b"   \n 3 \n", "txt", "x")

    def test_corrupt_pdf_raises(self):
        with self.assertRaises(processing.ExtractionError):
            processing.extract(b"%PDF-1.4 not really a pdf", "pdf")


class ValidationTests(SimpleTestCase):
    def test_rejects_bad_files(self):
        cases = [
            ("evil.exe", b"MZ..."),
            ("empty.pdf", b""),
            ("fake.pdf", b"hello"),
            ("fake.docx", b"%PDF"),
            ("binary.txt", b"abc\x00def"),
        ]
        for name, data in cases:
            with self.subTest(name=name), self.assertRaises(services.DocumentRejected):
                services.validate_upload(name, data)

    @override_settings(MAX_UPLOAD_MB=1)
    def test_rejects_oversized(self):
        with self.assertRaises(services.DocumentRejected):
            services.validate_upload("big.txt", b"a" * (1024 * 1024 + 1))


class IngestionTests(IsolatedStorageTestCase):
    def test_ingest_indexes_chunks_and_vectors(self):
        document = self.ingest()
        self.assertEqual(document.status, Document.Status.READY)
        self.assertGreater(document.chunk_count, 3)
        self.assertEqual(get_vector_store().count(), document.chunk_count)

    def test_duplicate_upload_rejected(self):
        self.ingest()
        with self.assertRaises(services.DocumentRejected):
            self.ingest(name="copy.txt")

    def test_embedding_failure_marks_failed_and_leaves_no_vectors(self):
        with mock.patch("assistant.llm.FakeEmbedder.embed", side_effect=LLMError("provider down")):
            document = self.ingest()
        self.assertEqual(document.status, Document.Status.FAILED)
        self.assertEqual(document.error_message, "provider down")
        self.assertEqual(DocumentChunk.objects.count(), 0)
        self.assertEqual(get_vector_store().count(), 0)

    def test_reprocess_replaces_chunks(self):
        document = self.ingest()
        count = document.chunk_count
        document = services.process_document(document.pk)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), count)
        self.assertEqual(get_vector_store().count(), count)

    def test_failed_reindex_keeps_previous_index(self):
        document = self.ingest()
        count = document.chunk_count
        with mock.patch("assistant.llm.FakeEmbedder.embed", side_effect=LLMError("provider down")):
            document = services.process_document(document.pk)
        self.assertEqual(document.status, Document.Status.READY)
        self.assertIn("previous index is still in use", document.error_message)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), count)
        self.assertEqual(get_vector_store().count(), count)

    def test_document_being_reindexed_stays_searchable(self):
        document = self.ingest()
        Document.objects.filter(pk=document.pk).update(status=Document.Status.PROCESSING)
        self.assertTrue(Document.searchable(document.embedding_model).filter(pk=document.pk).exists())

    def test_stale_busy_document_is_stuck(self):
        document = self.ingest()
        Document.objects.filter(pk=document.pk).update(status=Document.Status.PROCESSING)
        document.refresh_from_db()
        self.assertFalse(document.is_stuck)
        document.updated_at -= Document.STALE_AFTER * 2
        self.assertTrue(document.is_stuck)

    def test_progress_is_recorded(self):
        document = self.ingest()
        self.assertEqual(document.progress_done, document.chunk_count)
        self.assertEqual(document.progress_total, document.chunk_count)
        self.assertEqual(document.status_dict()["status"], "ready")

    def _interrupt(self, document, updated_at):
        """What a server restart mid-re-index leaves behind: busy, and nobody working on it."""
        Document.objects.filter(pk=document.pk).update(status=Document.Status.PROCESSING, progress_done=40,
                                                       progress_total=245, updated_at=updated_at)

    def test_interrupted_indexing_from_a_previous_process_is_resumed(self):
        document = self.ingest()
        self._interrupt(document, document.updated_at)
        with mock.patch.object(services, "_process_started", timezone.now() + timedelta(seconds=1)):
            self.assertEqual(services.resume_interrupted(), [document.pk])
        document.refresh_from_db()
        self.assertEqual(document.status, Document.Status.READY)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), document.chunk_count)
        self.assertEqual(get_vector_store().count(), document.chunk_count)

    def test_stale_indexing_is_resumed(self):
        document = self.ingest()
        self._interrupt(document, timezone.now() - Document.STALE_AFTER * 2)
        self.assertEqual(services.resume_interrupted(), [document.pk])
        self.assertEqual(Document.objects.get(pk=document.pk).status, Document.Status.READY)

    def test_live_indexing_is_not_restarted(self):
        document = self.ingest()
        self._interrupt(document, timezone.now())  # recent heartbeat: another process is on it
        self.assertEqual(services.resume_interrupted(), [])
        self._interrupt(document, timezone.now() - Document.STALE_AFTER * 2)
        with mock.patch.object(services, "_active", {document.pk}):  # this process is on it
            self.assertEqual(services.resume_interrupted(), [])
        self.assertEqual(Document.objects.get(pk=document.pk).status, Document.Status.PROCESSING)

    def test_missing_file_is_restored_from_bundle(self):
        document = self.ingest()
        source = Path(self._media) / "bundled-copy.txt"
        with document.file.open("rb") as handle:
            source.write_bytes(handle.read())
        document.file.storage.delete(document.file.name)  # the free plan's disk was wiped
        with mock.patch.object(services, "bundled_files", return_value={document.sha256: source}):
            document = services.process_document(document.pk)
        self.assertEqual(document.status, Document.Status.READY)
        self.assertEqual(document.error_message, "")
        self.assertTrue(document.file.storage.exists(document.file.name))

    def test_missing_file_without_bundle_fails_clearly(self):
        document = services.create_document(name="new.txt", data=SAMPLE_POLICIES.encode())
        document.file.storage.delete(document.file.name)
        with mock.patch.object(services, "bundled_files", return_value={}):
            document = services.process_document(document.pk)
        self.assertEqual(document.status, Document.Status.FAILED)
        self.assertIn("upload the file again", document.error_message)

    def test_failed_progress_write_does_not_abort_indexing(self):
        """Progress is cosmetic: a busy database ("database is locked") must not fail the run."""
        from django.db import OperationalError
        from django.db.models import QuerySet

        real_update = QuerySet.update

        def locked_for_progress(qs, **kwargs):
            if "progress_done" in kwargs and "status" not in kwargs:
                raise OperationalError("database is locked")
            return real_update(qs, **kwargs)

        document = services.create_document(name="new.txt", data=SAMPLE_POLICIES.encode())
        with mock.patch.object(QuerySet, "update", locked_for_progress):
            document = services.process_document(document.pk)
        self.assertEqual(document.status, Document.Status.READY)
        self.assertGreater(document.chunk_count, 0)

    def test_document_deleted_while_indexing(self):
        document = services.create_document(name="new.txt", data=SAMPLE_POLICIES.encode())
        real_embed = FakeEmbedder.embed

        def embed_then_delete(self_, texts):
            Document.objects.filter(pk=document.pk).delete()
            return real_embed(self_, texts)

        with mock.patch.object(FakeEmbedder, "embed", embed_then_delete):
            services.schedule_processing(document)  # must not raise
        self.assertFalse(DocumentChunk.objects.exists())
        self.assertFalse(services.is_active_here(document.pk))

    def test_delete_removes_vectors(self):
        document = self.ingest()
        document.delete()
        self.assertEqual(get_vector_store().count(), 0)


class DatabaseVectorStoreTests(IsolatedStorageTestCase):
    """The "database" backend must behave like the in-memory one, and survive a new process."""

    def setUp(self):
        super().setUp()
        self.document = self.ingest()

    def store(self, space="space-a"):
        from .vectorstore import DatabaseVectorStore

        return DatabaseVectorStore(space)

    def test_upsert_query_delete(self):
        store = self.store()
        store.upsert(["chunk-1", "chunk-2"], [[1.0, 0.0], [0.0, 1.0]], self.document.pk)
        self.assertEqual([m.id for m in store.query([0.9, 0.1], 2)], ["chunk-1", "chunk-2"])
        self.assertAlmostEqual(store.query([1.0, 0.0], 1)[0].score, 1.0, places=5)
        store.upsert(["chunk-1"], [[0.0, 1.0]], self.document.pk)  # re-upsert replaces, not duplicates
        self.assertEqual(store.count(), 2)
        store.delete_document(self.document.pk)
        self.assertEqual(store.count(), 0)
        self.assertEqual(store.query([1.0, 0.0], 3), [])

    def test_new_instance_sees_saved_vectors(self):
        """Like a server restart: a fresh store instance reads what an earlier one wrote."""
        self.store().upsert(["chunk-9"], [[0.6, 0.8]], self.document.pk)
        self.assertEqual(self.store().query([0.6, 0.8], 1)[0].id, "chunk-9")

    def test_embedding_spaces_are_isolated(self):
        self.store("space-a").upsert(["chunk-1"], [[1.0, 0.0]], self.document.pk)
        self.assertEqual(self.store("space-b").query([1.0, 0.0], 5), [])

    def test_deleting_document_removes_its_vectors(self):
        from .models import VectorEntry

        self.store().upsert(["chunk-1"], [[1.0, 0.0]], self.document.pk)
        self.document.delete()
        self.assertFalse(VectorEntry.objects.exists())

    def test_full_pipeline_on_database_backend(self):
        from assistant import rag

        from . import vectorstore

        with override_settings(VECTOR_STORE_BACKEND="database"):
            vectorstore.get_vector_store.cache_clear()
            document = services.process_document(self.document.pk)
            self.assertEqual(document.status, Document.Status.READY)
            hits = rag.retrieve("non-vegetarian food lunch")
            self.assertEqual(hits[0].chunk.policy_title, "Food and Hygiene Policy")
        vectorstore.get_vector_store.cache_clear()


class DocumentViewTests(IsolatedStorageTestCase):
    def setUp(self):
        super().setUp()
        self.admin = User.objects.create_user("admin", "admin@example.com", "pw-123456789", role=User.Role.ADMIN)
        self.user = User.objects.create_user("user", "user@example.com", "pw-123456789")

    def test_reindex_starts_immediately_and_reports_json(self):
        document = self.ingest()
        self.client.force_login(self.admin)
        response = self.client.post(reverse("documents:reprocess", args=[document.pk]), HTTP_ACCEPT="application/json")
        self.assertEqual(response.status_code, 202)
        body = response.json()
        self.assertTrue(body["started"])
        self.assertEqual(body["document"]["status"], "ready")  # inline in tests; a thread in production
        self.assertEqual(body["document"]["chunk_count"], document.chunk_count)

    def test_reindex_refused_while_indexing(self):
        document = self.ingest()
        self.client.force_login(self.admin)
        Document.objects.filter(pk=document.pk).update(status=Document.Status.PROCESSING)
        with mock.patch.object(services, "schedule_processing") as schedule:
            response = self.client.post(reverse("documents:reprocess", args=[document.pk]),
                                        HTTP_ACCEPT="application/json")
            schedule.assert_not_called()
        self.assertEqual(response.status_code, 409)
        self.assertFalse(response.json()["started"])

    def test_reindex_form_post_without_javascript(self):
        document = self.ingest()
        self.client.force_login(self.admin)
        response = self.client.post(reverse("documents:reprocess", args=[document.pk]))
        self.assertRedirects(response, reverse("documents:list"))
        self.assertEqual(Document.objects.get(pk=document.pk).status, Document.Status.READY)

    def test_status_endpoint_shows_progress_and_resumes_stalled_indexing(self):
        document = self.ingest()
        self.client.force_login(self.admin)
        Document.objects.filter(pk=document.pk).update(
            status=Document.Status.PROCESSING, progress_done=8, progress_total=20,
            updated_at=timezone.now(),
        )
        row = self.client.get(reverse("documents:status")).json()["documents"][0]
        self.assertEqual(row["status"], "processing")
        self.assertEqual(row["progress_label"], "Embedding 8 of 20 chunks")
        self.assertEqual(row["progress_percent"], 40)
        self.assertTrue(row["serving_previous"])
        Document.objects.filter(pk=document.pk).update(updated_at=timezone.now() - Document.STALE_AFTER * 2)
        row = self.client.get(reverse("documents:status")).json()["documents"][0]
        self.assertEqual(row["status"], "ready")
        self.assertFalse(row["busy"])
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse("documents:status")).status_code, 403)

    def test_non_admin_forbidden(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse("documents:list")).status_code, 403)
        self.assertEqual(self.client.get(reverse("documents:api-list")).status_code, 403)

    def test_admin_upload_via_page(self):
        from django.core.files.uploadedfile import SimpleUploadedFile

        self.client.force_login(self.admin)
        upload = SimpleUploadedFile("p.txt", SAMPLE_POLICIES.encode(), content_type="text/plain")
        response = self.client.post(reverse("documents:list"), {"file": upload, "title": "Policies", "visibility": "all"})
        self.assertRedirects(response, reverse("documents:list"))
        self.assertEqual(Document.objects.get().status, Document.Status.READY)

    def test_api_upload_rejects_bad_visibility(self):
        from django.core.files.uploadedfile import SimpleUploadedFile

        self.client.force_login(self.admin)
        upload = SimpleUploadedFile("p.txt", b"hello world policy", content_type="text/plain")
        response = self.client.post(reverse("documents:api-upload"), {"file": upload, "visibility": "everyone"})
        self.assertEqual(response.status_code, 400)
