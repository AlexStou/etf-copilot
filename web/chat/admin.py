from django.contrib import admin

from .models import Conversation, Message, ToolCall


class ToolCallInline(admin.TabularInline):
    model = ToolCall
    extra = 0
    readonly_fields = ("order", "name", "arguments", "result")


class MessageInline(admin.TabularInline):
    model = Message
    extra = 0
    readonly_fields = ("role", "content", "is_error", "stopped_early", "created_at")
    show_change_link = True


@admin.register(Conversation)
class ConversationAdmin(admin.ModelAdmin):
    list_display = ("__str__", "created_at", "updated_at")
    inlines = [MessageInline]


@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    list_display = ("role", "conversation", "created_at", "is_error")
    list_filter = ("role", "is_error")
    inlines = [ToolCallInline]
