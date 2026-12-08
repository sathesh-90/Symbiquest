"""
Put uploaded document files back into MEDIA_ROOT from the copies bundled in data/.

On hosts without a persistent disk (e.g. Render's free plan) MEDIA_ROOT is empty after
every restart. Answers don't need the files (text and vectors are in the database), but
"Re-index" does. Files are matched by SHA-256, so only identical files are restored.

    python manage.py restore_documents
"""
from django.core.management.base import BaseCommand

from documents.models import Document
from documents.services import bundled_files, restore_from_bundle


class Command(BaseCommand):
    help = "Restore missing document files from the bundled data/ folder (matched by SHA-256)."

    def handle(self, *args, **options):
        bundled = bundled_files()
        restored = missing = 0
        for document in Document.objects.all():
            if document.file and document.file.storage.exists(document.file.name):
                continue
            if restore_from_bundle(document, bundled):
                restored += 1
            else:
                missing += 1
        self.stdout.write(f"Document files restored: {restored}; not available to restore: {missing}")
