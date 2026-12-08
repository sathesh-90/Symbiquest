import logging

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.contrib import messages
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from rest_framework import status
from rest_framework.decorators import api_view, throttle_classes
from rest_framework.response import Response
from rest_framework.throttling import UserRateThrottle

from documents import services as document_services
from documents.models import Document

from . import rag, tools
from .models import ChatMessage, ChatSession

logger = logging.getLogger("suchitra")


class ChatThrottle(UserRateThrottle):
    scope = "chat"  # rate from REST_FRAMEWORK["DEFAULT_THROTTLE_RATES"]["chat"], keyed per user


class ToolsThrottle(UserRateThrottle):
    scope = "tools"


def _searchable_documents():
    try:
        signature = rag.get_llm().embedding_signature
    except rag.LLMError:
        return Document.objects.none()
    return Document.searchable(signature)


def _index_state(user) -> dict:
    """What Chat can answer from right now, for this user (same rules as retrieval)."""
    document_services.resume_interrupted()  # a restart must not leave indexing stalled
    visible = Document.allowed_visibilities(user)
    return {
        "has_documents": _searchable_documents().filter(visibility__in=visible).exists(),
        "indexing": Document.objects.filter(
            status__in=[Document.Status.PENDING, Document.Status.PROCESSING], visibility__in=visible
        ).exists(),
    }


@login_required
def chat(request, session_id=None):
    sessions = request.user.chat_sessions.all()[:50]
    active = None
    if session_id:
        active = ChatSession.objects.filter(pk=session_id, user=request.user).first()
        if active is None:
            # Typically a link from another account in the same browser, or a deleted chat.
            # Same message for "missing" and "not yours", so other users' chats can't be probed.
            messages.info(request, "That conversation isn't available in your account, so a new one has been started.")
            return redirect("assistant:chat")
    state = _index_state(request.user)
    return render(
        request,
        "assistant/chat.html",
        {
            "sessions": sessions,
            "active": active,
            "messages_json": [m.as_dict() for m in active.messages.all()] if active else [],
            "has_documents": state["has_documents"],
            "documents_indexing": state["indexing"],
            "web_search_enabled": tools.web_search_enabled(),
            "max_question_chars": settings.RAG["MAX_QUESTION_CHARS"],
        },
    )


@login_required
def index_status(request):
    """Polled by the chat page while documents are indexing, so it updates without a reload."""
    return JsonResponse(_index_state(request.user))


@api_view(["POST"])
@throttle_classes([ChatThrottle])
def ask(request):
    question = request.data.get("question")
    session_id = request.data.get("session_id")
    try:
        question = rag.validate_question(question)
    except rag.InvalidQuestion as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)

    if session_id:
        session = ChatSession.objects.filter(pk=session_id, user=request.user).first()
        if session is None:
            return Response({"error": "Conversation not found."}, status=status.HTTP_404_NOT_FOUND)
    else:
        session = ChatSession.objects.create(user=request.user, title=question[:80])

    history = session.history(settings.RAG["HISTORY_MESSAGES"])
    answer = rag.answer_question(question, user=request.user, history=history)

    with transaction.atomic():
        ChatMessage.objects.create(session=session, role=ChatMessage.Role.USER, content=question)
        reply = ChatMessage.objects.create(
            session=session,
            role=ChatMessage.Role.ASSISTANT,
            content=answer.text,
            status=answer.status,
            citations=answer.citations,
            latency_ms=answer.latency_ms,
        )
        session.save(update_fields=["updated_at"])
    logger.info("chat user=%s status=%s latency_ms=%s", request.user.pk, answer.status, answer.latency_ms)
    return Response({"session_id": session.pk, "session_title": session.title, "message": reply.as_dict()})


@api_view(["GET", "DELETE"])
def session_detail(request, session_id):
    session = get_object_or_404(ChatSession, pk=session_id, user=request.user)
    if request.method == "DELETE":
        session.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)
    return Response({"id": session.pk, "title": session.title, "messages": [m.as_dict() for m in session.messages.all()]})


@api_view(["POST"])
def feedback(request, message_id):
    message = get_object_or_404(
        ChatMessage, pk=message_id, session__user=request.user, role=ChatMessage.Role.ASSISTANT
    )
    value = request.data.get("feedback", "")
    if value not in {"", *ChatMessage.Feedback.values}:
        return Response({"error": "Invalid feedback."}, status=status.HTTP_400_BAD_REQUEST)
    message.feedback = value
    message.save(update_fields=["feedback"])
    return Response({"id": message.pk, "feedback": message.feedback})


@api_view(["POST"])
@throttle_classes([ToolsThrottle])
def web_search(request):
    try:
        query = rag.validate_question(request.data.get("query"))
        results = tools.web_search(query)
    except rag.InvalidQuestion as exc:
        return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
    except tools.ToolError as exc:
        return Response({"error": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
    return Response({"results": results, "disclaimer": "These web results are not from the school's policy documents."})
