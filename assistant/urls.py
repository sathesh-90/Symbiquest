from django.urls import path

from . import views

app_name = "assistant"

urlpatterns = [
    path("", views.chat, name="chat"),
    path("<int:session_id>/", views.chat, name="session"),
    path("api/index-status/", views.index_status, name="api-index-status"),
    path("api/ask/", views.ask, name="api-ask"),
    path("api/sessions/<int:session_id>/", views.session_detail, name="api-session"),
    path("api/messages/<int:message_id>/feedback/", views.feedback, name="api-feedback"),
    path("api/web-search/", views.web_search, name="api-web-search"),
]
