"""Answers the platform health probe before Django's host and HTTPS checks.

Hosting platforms probe /health/ from inside their network, often with an internal IP or
hostname as the Host header and over plain HTTP. Django would reject that Host (400) or
redirect to HTTPS (301), and the platform would mark the deploy as failed. The probe only
learns whether the database is reachable, so answering it unconditionally is safe.
"""
from .views import health_response


class HealthCheckMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path == "/health/" and request.method in ("GET", "HEAD"):
            return health_response()
        return self.get_response(request)
