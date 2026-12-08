"""Database tables for the chat.

Conversation 1 --- * Message 1 --- * ToolCall

Storing every tool call next to the answer it produced means any number shown to the user
can be traced back to the exact calculation (and later checked by automatic evals).
"""

import uuid

from django.db import models


class Conversation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # Conversations belong to a browser session until user accounts are added.
    session_key = models.CharField(max_length=40, db_index=True)
    # Hashed visitor address, only for usage limits (see limits.py). Never the raw IP.
    client_id = models.CharField(max_length=32, blank=True, db_index=True)
    title = models.CharField(max_length=120, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return self.title or f"Conversation {self.created_at:%Y-%m-%d %H:%M}"

    def history_for_llm(self, max_messages: int = 12) -> list[dict]:
        """The last few user/assistant turns, in the format the agent expects."""
        recent = list(self.messages.order_by("-created_at", "-id")[:max_messages])
        return [{"role": m.role, "content": m.content} for m in reversed(recent)]


class Message(models.Model):
    class Role(models.TextChoices):
        USER = "user", "User"
        ASSISTANT = "assistant", "Assistant"

    conversation = models.ForeignKey(
        Conversation, on_delete=models.CASCADE, related_name="messages"
    )
    role = models.CharField(max_length=10, choices=Role.choices)
    content = models.TextField()
    is_error = models.BooleanField(default=False)  # e.g. Azure unreachable
    stopped_early = models.BooleanField(default=False)  # agent hit its step limit
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self) -> str:
        return f"{self.role}: {self.content[:60]}"


class ToolCall(models.Model):
    message = models.ForeignKey(Message, on_delete=models.CASCADE, related_name="tool_calls")
    order = models.PositiveSmallIntegerField()
    name = models.CharField(max_length=64)
    arguments = models.JSONField(default=dict)
    result = models.JSONField(default=dict)

    class Meta:
        ordering = ["order"]

    @property
    def failed(self) -> bool:
        return "error" in self.result

    def __str__(self) -> str:
        return f"{self.name}({self.arguments})"
