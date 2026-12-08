"""A tiny endpoint for Azure's health probes."""

from django.http import HttpResponse


class HealthCheckMiddleware:
    """Answer /healthz before anything else.

    Azure's probes call the container by its internal IP address, which is not in
    ALLOWED_HOSTS, and they don't need sessions or a database. So this runs first and
    returns straight away.
    """

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path == "/healthz":
            return HttpResponse("ok", content_type="text/plain")
        return self.get_response(request)
