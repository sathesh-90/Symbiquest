from unittest import mock

from django.test import SimpleTestCase, override_settings
from django.urls import reverse

from accounts.models import User
from documents.models import Document
from documents.testing import IsolatedStorageTestCase
from documents.vectorstore import collection_name_for

from . import llm, rag
from .llm import LLMError
from .management.commands.run_eval import score
from .models import ChatMessage, ChatSession


class ValidationTests(SimpleTestCase):
    def test_rejects_bad_questions(self):
        for value in (None, 42, "", "   ", "?!?!", "x" * 5000):
            with self.subTest(value=str(value)[:20]), self.assertRaises(rag.InvalidQuestion):
                rag.validate_question(value)

    def test_normalises_whitespace(self):
        self.assertEqual(rag.validate_question("  what\n is   this? "), "what is this?")

    def test_bm25_prefers_rare_exact_terms(self):
        docs = [(1, "food is served at lunch"), (2, "non-vegetarian food is not served"), (3, "bus timings")]
        scores = rag.bm25_scores("non-vegetarian food", docs)
        self.assertEqual(max(scores, key=scores.get), 2)
        self.assertNotIn(3, scores)


class AnswerTests(IsolatedStorageTestCase):
    def setUp(self):
        super().setUp()
        self.ingest()

    def test_answers_with_valid_citation(self):
        answer = rag.answer_question("Is non-vegetarian food served to children at lunch?")
        self.assertEqual(answer.status, "answered")
        self.assertTrue(answer.citations)
        self.assertIn("[1]", answer.text)
        self.assertEqual(answer.citations[0]["ref"], 1)

    def test_unrelated_question_not_found_without_calling_chat_model(self):
        with mock.patch("assistant.llm.FakeChat.complete_json") as chat:
            answer = rag.answer_question("Capital city France Paris Eiffel?")
        self.assertEqual(answer.status, "not_found")
        chat.assert_not_called()

    def test_model_saying_unanswerable_is_respected(self):
        with mock.patch("assistant.llm.FakeChat.complete_json", return_value={"answerable": False, "answer": "", "sources": []}):
            answer = rag.answer_question("Is non-vegetarian food served at lunch?")
        self.assertEqual(answer.status, "not_found")
        self.assertEqual(answer.citations, [])

    def test_answer_citing_unknown_sources_is_discarded(self):
        fake = {"answerable": True, "answer": "Yes, steak daily [S99].", "sources": ["S99"]}
        with mock.patch("assistant.llm.FakeChat.complete_json", return_value=fake):
            answer = rag.answer_question("Is non-vegetarian food served at lunch?")
        self.assertEqual(answer.status, "not_found")

    def test_malformed_model_output_is_safe(self):
        with mock.patch("assistant.llm.FakeChat.complete_json", return_value={"answerable": "yes", "answer": None}):
            answer = rag.answer_question("Is non-vegetarian food served at lunch?")
        self.assertEqual(answer.status, "not_found")

    def test_provider_error_reported(self):
        with mock.patch("assistant.llm.FakeEmbedder.embed", side_effect=LLMError("The AI provider could not be reached.")):
            answer = rag.answer_question("Is non-vegetarian food served?")
        self.assertEqual(answer.status, "error")
        self.assertIn("could not be reached", answer.text)

    def test_rejected_question_never_reaches_model(self):
        with mock.patch("assistant.llm.FakeEmbedder.embed") as embed:
            answer = rag.answer_question("   ")
        self.assertEqual(answer.status, "rejected")
        embed.assert_not_called()

    def test_suggested_and_draft_sources_are_labelled_for_the_model(self):
        retrieved = rag.retrieve("maternity leave 26 weeks expulsion bullying")
        context, _ = rag.format_sources(retrieved)
        self.assertIn("NOT YET APPROVED", context)

    def test_failed_documents_are_not_retrieved(self):
        Document.objects.update(status=Document.Status.FAILED)
        self.assertEqual(rag.retrieve("non-vegetarian food"), [])


class VisibilityTests(IsolatedStorageTestCase):
    def test_user_cannot_retrieve_admin_only_documents(self):
        self.ingest(visibility=Document.Visibility.ADMINS)
        user = User.objects.create_user("u", "u@example.com", "pw-123456789")
        admin = User.objects.create_user("a", "a@example.com", "pw-123456789", role=User.Role.ADMIN)
        self.assertEqual(rag.retrieve("non-vegetarian food", user=user), [])
        self.assertTrue(rag.retrieve("non-vegetarian food", user=admin))


class ChatApiTests(IsolatedStorageTestCase):
    def setUp(self):
        super().setUp()
        self.ingest()
        self.user = User.objects.create_user("u", "u@example.com", "pw-123456789")
        self.other = User.objects.create_user("o", "o@example.com", "pw-123456789")
        self.client.force_login(self.user)

    def ask(self, **data):
        return self.client.post(reverse("assistant:api-ask"), data, content_type="application/json")

    def test_requires_login(self):
        self.client.logout()
        self.assertEqual(self.ask(question="hi there").status_code, 403)

    def test_ask_creates_session_and_messages(self):
        response = self.ask(question="Is non-vegetarian food served at lunch?")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["message"]["status"], "answered")
        session = ChatSession.objects.get(pk=body["session_id"])
        self.assertEqual(session.messages.count(), 2)

        follow_up = self.ask(question="What about snacks?", session_id=session.pk)
        self.assertEqual(follow_up.json()["session_id"], session.pk)
        self.assertEqual(session.messages.count(), 4)

    def test_empty_question_400(self):
        self.assertEqual(self.ask(question="  ").status_code, 400)
        self.assertEqual(ChatSession.objects.count(), 0)

    def test_cannot_use_another_users_session(self):
        session = ChatSession.objects.create(user=self.other)
        self.assertEqual(self.ask(question="hello policy", session_id=session.pk).status_code, 404)
        self.assertEqual(self.client.get(reverse("assistant:api-session", args=[session.pk])).status_code, 404)
        response = self.client.get(reverse("assistant:session", args=[session.pk]), follow=True)
        self.assertRedirects(response, reverse("assistant:chat"))
        self.assertContains(response, "isn&#x27;t available in your account")
        missing = self.client.get(reverse("assistant:session", args=[99999]), follow=True)
        self.assertEqual(list(missing.context["messages"])[0].message, list(response.context["messages"])[0].message)

    def test_feedback(self):
        message_id = self.ask(question="Is non-vegetarian food served at lunch?").json()["message"]["id"]
        url = reverse("assistant:api-feedback", args=[message_id])
        self.assertEqual(self.client.post(url, {"feedback": "up"}, content_type="application/json").status_code, 200)
        self.assertEqual(ChatMessage.objects.get(pk=message_id).feedback, "up")
        self.assertEqual(self.client.post(url, {"feedback": "love"}, content_type="application/json").status_code, 400)

    def test_delete_session(self):
        session_id = self.ask(question="Is non-vegetarian food served at lunch?").json()["session_id"]
        response = self.client.delete(reverse("assistant:api-session", args=[session_id]))
        self.assertEqual(response.status_code, 204)
        self.assertFalse(ChatSession.objects.exists())

    def test_web_search_disabled_returns_503(self):
        response = self.client.post(reverse("assistant:api-web-search"), {"query": "school fees"}, content_type="application/json")
        self.assertEqual(response.status_code, 503)

    def test_chat_page_renders(self):
        self.assertEqual(self.client.get(reverse("assistant:chat")).status_code, 200)

    def test_footer_on_normal_pages_but_not_full_height_chat(self):
        self.assertNotContains(self.client.get(reverse("assistant:chat")), "site-footer")
        page = self.client.get(reverse("support:list"))
        self.assertContains(page, "site-footer")
        self.assertContains(page, "admissions@suchitra.in")


class ProviderSelectionTests(SimpleTestCase):
    def resolve(self, **overrides):
        base = {"LLM_PROVIDER": "auto", "EMBEDDING_PROVIDER": "auto", "OPENAI_API_KEY": "", "GROQ_API_KEY": ""}
        with override_settings(**{**base, **overrides}):
            return llm.resolve_chat_provider(), llm.resolve_embedding_provider()

    def test_auto_prefers_openai(self):
        self.assertEqual(self.resolve(OPENAI_API_KEY="sk", GROQ_API_KEY="gsk"), ("openai", "openai"))

    def test_auto_falls_back_to_groq_with_local_embeddings(self):
        self.assertEqual(self.resolve(GROQ_API_KEY="gsk"), ("groq", "local"))

    def test_explicit_groq_overrides_openai_key(self):
        self.assertEqual(self.resolve(OPENAI_API_KEY="sk", GROQ_API_KEY="gsk", LLM_PROVIDER="groq",
                                      EMBEDDING_PROVIDER="local"), ("groq", "local"))

    def test_no_keys_is_a_clear_error(self):
        with self.assertRaisesMessage(llm.LLMError, "GROQ_API_KEY"):
            self.resolve()

    def test_missing_groq_key_names_the_right_variable(self):
        with override_settings(GROQ_API_KEY=""), self.assertRaisesMessage(llm.LLMError, "GROQ_API_KEY is missing"):
            llm.OpenAICompatibleChat(label="Groq", api_key="", model="m")

    def test_collections_are_separated_by_embedding_model(self):
        a = collection_name_for("policy_chunks", "openai-text-embedding-3-small")
        b = collection_name_for("policy_chunks", "local-all-minilm-l6-v2")
        self.assertNotEqual(a, b)
        self.assertRegex(a, r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


class IndexConsistencyTests(IsolatedStorageTestCase):
    def test_documents_from_another_embedding_model_are_ignored_and_reported(self):
        self.ingest()
        self.assertIsNone(rag.index_problem())
        Document.objects.update(embedding_model="openai-text-embedding-3-small")
        self.assertEqual(rag.retrieve("non-vegetarian food"), [])
        self.assertIn("Re-index", rag.index_problem())


class EvalScoringTests(SimpleTestCase):
    case = {"expected_status": "answered", "expected_policies": ["Food and Hygiene Policy"],
            "must_include": [["not served", "no non-veg"]]}

    def make(self, status, text, title):
        return rag.Answer(status=status, text=text, citations=[{"policy_title": title}] if title else [])

    def test_pass_requires_status_citation_and_facts(self):
        self.assertTrue(score(self.case, self.make("answered", "It is not served [1].", "Food and Hygiene Policy"))["passed"])
        self.assertFalse(score(self.case, self.make("answered", "It is not served [1].", "Other Policy"))["passed"])
        self.assertFalse(score(self.case, self.make("answered", "Yes, daily.", "Food and Hygiene Policy"))["passed"])

    def test_unicode_spaces_and_hyphens_are_normalised(self):
        case = {**self.case, "must_include": [["26 weeks"], ["stand-down"]]}
        answer = self.make("answered", "26 weeks; stand‑down [1]", "Food and Hygiene Policy")
        self.assertTrue(score(case, answer)["passed"])

    def test_unanswerable_must_abstain(self):
        case = {"expected_status": "not_found"}
        self.assertTrue(score(case, self.make("not_found", "", None))["passed"])
        self.assertFalse(score(case, self.make("answered", "Fees are 1 lakh.", "X"))["passed"])


class IndexStatusTests(IsolatedStorageTestCase):
    """Admin dashboard and Chat agree on what is indexed, at every stage."""

    def setUp(self):
        super().setUp()
        self.admin = User.objects.create_user("admin", "a@example.com", "pw-123456789", role=User.Role.ADMIN)
        self.user = User.objects.create_user("u", "u@example.com", "pw-123456789")

    def chat_page(self):
        return self.client.get(reverse("assistant:chat")).content.decode()

    def status(self):
        return self.client.get(reverse("assistant:api-index-status")).json()

    def test_upload_to_cited_answer(self):
        """The whole flow: upload -> extract -> chunk -> embed -> store -> Chat answers with citations."""
        from django.core.files.uploadedfile import SimpleUploadedFile

        from documents.models import DocumentChunk, VectorEntry
        from documents.testing import SAMPLE_POLICIES

        self.client.force_login(self.user)
        self.assertEqual(self.status(), {"has_documents": False, "indexing": False})
        self.assertIn("No policy documents are indexed yet", self.chat_page())

        self.client.force_login(self.admin)
        upload = SimpleUploadedFile("policies.txt", SAMPLE_POLICIES.encode(), content_type="text/plain")
        self.client.post(reverse("documents:list"), {"file": upload, "title": "Policies", "visibility": "all"})
        document = Document.objects.get()
        self.assertEqual(document.status, Document.Status.READY)
        self.assertGreater(document.chunk_count, 0)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), document.chunk_count)
        with override_settings(VECTOR_STORE_BACKEND="database"):
            from documents.vectorstore import get_vector_store

            get_vector_store.cache_clear()
            self.client.post(reverse("documents:reprocess", args=[document.pk]), HTTP_ACCEPT="application/json")
            self.assertEqual(VectorEntry.objects.filter(document=document).count(), document.chunk_count)

            self.client.force_login(self.user)
            self.assertEqual(self.status(), {"has_documents": True, "indexing": False})
            self.assertNotIn('id="index-banner"', self.chat_page())
            response = self.client.post(reverse("assistant:api-ask"),
                                        {"question": "Is non-vegetarian food served to children at lunch?"},
                                        content_type="application/json")
            get_vector_store.cache_clear()
        message = response.json()["message"]
        self.assertEqual(message["status"], "answered")
        self.assertTrue(message["citations"])
        self.assertEqual(message["citations"][0]["document"], "Policies")

    def test_reindex_in_progress_keeps_chat_answering(self):
        """The reported bug: dashboard said Processing while Chat said nothing was indexed."""
        document = self.ingest()
        Document.objects.filter(pk=document.pk).update(status=Document.Status.PROCESSING)
        self.client.force_login(self.user)
        self.assertEqual(self.status(), {"has_documents": True, "indexing": True})
        self.assertNotIn("No policy documents are indexed yet", self.chat_page())
        self.assertTrue(rag.retrieve("non-vegetarian food"))

    def test_first_upload_still_indexing(self):
        from documents import services
        from documents.testing import SAMPLE_POLICIES

        services.create_document(name="p.txt", data=SAMPLE_POLICIES.encode())  # pending, not yet embedded
        self.client.force_login(self.user)
        self.assertEqual(self.status(), {"has_documents": False, "indexing": True})
        page = self.chat_page()
        self.assertIn("being indexed", page)
        self.assertIn("data-indexing", page)

    def test_failed_document_is_not_searchable(self):
        document = self.ingest()
        Document.objects.filter(pk=document.pk).update(status=Document.Status.FAILED, embedding_model="")
        self.client.force_login(self.user)
        self.assertEqual(self.status(), {"has_documents": False, "indexing": False})
        self.assertEqual(rag.retrieve("non-vegetarian food"), [])
