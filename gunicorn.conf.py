"""Gunicorn settings read automatically from the working directory (the Docker image's /app)."""
import threading


def post_worker_init(worker):
    """Restart document indexing that a previous process left unfinished.

    Hosted instances restart without warning (deploys, running out of memory, free-plan sleep);
    indexing runs in a background thread that dies with the process. Runs a few seconds after
    start-up, in the background, so the server answers its health check first.
    """

    def resume():
        try:
            from django.db import close_old_connections

            from documents.services import resume_interrupted

            resumed = resume_interrupted()
            if resumed:
                worker.log.info("Resumed interrupted indexing of documents %s", resumed)
            close_old_connections()
        except Exception:  # noqa: BLE001 - e.g. database not reachable yet; page loads retry it
            worker.log.exception("Could not check for interrupted indexing")

    threading.Timer(5.0, resume).start()
