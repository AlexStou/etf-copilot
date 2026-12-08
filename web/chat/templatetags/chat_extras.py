"""Template filters for the chat pages."""

import json

import markdown as md
import nh3
from django import template
from django.utils.safestring import mark_safe

register = template.Library()

_ALLOWED_TAGS = {
    "p", "br", "strong", "em", "ul", "ol", "li", "code", "pre", "blockquote",
    "h3", "h4", "table", "thead", "tbody", "tr", "th", "td", "hr", "a",
}  # fmt: skip


@register.filter
def render_markdown(text: str) -> str:
    """Convert the model's markdown to HTML, then remove anything unsafe.

    The answer comes from an LLM, so it is treated as untrusted input: only plain formatting
    tags survive (no scripts, styles or event handlers).
    """
    html = md.markdown(text or "", extensions=["tables", "sane_lists"])
    clean = nh3.clean(html, tags=_ALLOWED_TAGS, attributes={"a": {"href"}})
    return mark_safe(clean)  # noqa: S308 - sanitised by nh3 just above


@register.filter
def call_signature(call) -> str:
    args = ", ".join(f"{k}={v}" for k, v in call.arguments.items())
    return f"{call.name}({args})"


@register.filter
def pretty_json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)
