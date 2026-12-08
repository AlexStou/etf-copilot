"""Usage limits for the public website.

Every question costs Azure OpenAI tokens, so a public demo needs a ceiling:

* per visitor: CHAT_LIMIT_PER_HOUR questions in the last hour
* whole site:  CHAT_LIMIT_PER_DAY questions since midnight (Athens time)

Counts come from the database, so they hold across several web server processes and
container restarts. Visitors are identified by a salted hash of their IP address; clearing
cookies doesn't reset the limit, and the raw address is never stored.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta

from django.conf import settings
from django.http import HttpRequest
from django.utils import timezone

from .models import Message


def client_ip(request: HttpRequest) -> str:
    """The visitor's address.

    Azure's ingress appends the real address to X-Forwarded-For, so the *last* entry is the
    trustworthy one; anything before it could have been sent by the visitor.
    """
    forwarded = request.META.get("HTTP_X_FORWARDED_FOR", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.META.get("REMOTE_ADDR", "")


def client_id(request: HttpRequest) -> str:
    salted = f"{settings.SECRET_KEY}:{client_ip(request)}".encode()
    return hashlib.sha256(salted).hexdigest()[:32]


def limit_message(client: str) -> str | None:
    """None if the question may go ahead, otherwise a polite explanation."""
    now = timezone.now()
    # Count answers the model actually produced; refused questions don't use the budget.
    questions = Message.objects.filter(role=Message.Role.ASSISTANT, is_error=False)

    per_hour = settings.CHAT_LIMIT_PER_HOUR
    recent = questions.filter(
        conversation__client_id=client, created_at__gte=now - timedelta(hours=1)
    ).count()
    if recent >= per_hour:
        return (
            f"You've reached the limit of {per_hour} questions per hour for this demo. "
            "Please try again a bit later."
        )

    per_day = settings.CHAT_LIMIT_PER_DAY
    midnight = timezone.localtime(now).replace(hour=0, minute=0, second=0, microsecond=0)
    if questions.filter(created_at__gte=midnight).count() >= per_day:
        return (
            "The demo has reached its daily question limit (it runs on a small budget). "
            "Please come back tomorrow."
        )
    return None
