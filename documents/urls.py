from django.urls import path

from . import views

app_name = "documents"

urlpatterns = [
    path("", views.document_list, name="list"),
    path("status/", views.document_status, name="status"),
    path("<int:pk>/delete/", views.document_delete, name="delete"),
    path("<int:pk>/reprocess/", views.document_reprocess, name="reprocess"),
    path("api/", views.api_list, name="api-list"),
    path("api/upload/", views.api_upload, name="api-upload"),
]
