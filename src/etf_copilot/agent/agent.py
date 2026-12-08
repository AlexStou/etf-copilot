"""The agent: a tool-calling loop around the LLM.

1. Send the conversation plus the tool descriptions to the model.
2. If the model asks for tools, run them (our tested Python code) and send back the results.
3. Repeat until the model answers in plain text, or a safety limit on rounds is reached.

Every tool call is recorded in a trace, so the UI can show "how the answer was computed" and
the evals can check that each number came from a tool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from typing import Any

from etf_copilot.agent.tools import TOOL_SCHEMAS, EtfTools


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AgentReply:
    text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    stopped_early: bool = False  # True if the round limit was hit


def load_system_prompt(tools: EtfTools, today: date | None = None) -> str:
    base = resources.files("etf_copilot.agent").joinpath("prompts/system.md").read_text("utf-8")
    cov = tools.get_data_coverage()
    context = (
        f"\n\nCONTEXT\nToday is {(today or date.today()).isoformat()}. Monthly data is available "
        f"from {cov['first_month']} to {cov['last_month']}. Real daily ETF prices are available "
        f"for: {', '.join(sorted(tools.market.etf_daily)) or 'none'}."
    )
    return base + context


STEP_LIMIT_NOTE = (
    "(System note: the tool-call limit for this question has been reached. Answer the user "
    "now using only the tool results above. If something could not be computed, say so "
    "briefly. Do not mention this note.)"
)


class EtfAgent:
    def __init__(
        self,
        client: Any,
        model: str,
        tools: EtfTools,
        max_tool_rounds: int = 6,
        temperature: float | None = None,
    ):
        self.client = client
        self.model = model
        self.tools = tools
        self.max_tool_rounds = max_tool_rounds
        # None = use the model's default. Reasoning models (e.g. gpt-5-mini) only accept that.
        self.temperature = temperature
        self.system_prompt = load_system_prompt(tools)

    def _complete(self, messages: list[dict], allow_tools: bool = True) -> Any:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if allow_tools:
            kwargs |= {"tools": getattr(self.tools, "schemas", TOOL_SCHEMAS), "tool_choice": "auto"}
        if self.temperature is None:
            return self.client.chat.completions.create(**kwargs)
        try:
            return self.client.chat.completions.create(**kwargs, temperature=self.temperature)
        except Exception as exc:  # the SDK's BadRequestError; kept generic for fake clients
            if "temperature" not in str(exc):
                raise
            # This model does not accept a custom temperature: remember that and retry.
            self.temperature = None
            return self.client.chat.completions.create(**kwargs)

    def ask(self, question: str, history: list[dict] | None = None) -> AgentReply:
        """Answer one user message. ``history`` holds earlier user/assistant turns."""
        messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        messages += history or []
        messages.append({"role": "user", "content": question})
        records: list[ToolCallRecord] = []

        for _ in range(self.max_tool_rounds):
            msg = self._complete(messages).choices[0].message
            calls = msg.tool_calls or []
            if not calls:
                return AgentReply(text=msg.content or "", tool_calls=records)

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.function.name,
                                "arguments": c.function.arguments,
                            },
                        }
                        for c in calls
                    ],
                }
            )
            for c in calls:
                result_json = self.tools.call(c.function.name, c.function.arguments)
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"_raw": c.function.arguments}
                records.append(ToolCallRecord(c.function.name, args, json.loads(result_json)))
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result_json})

        # Step limit reached: one last turn WITHOUT tools, so the user still gets an answer
        # built from what was gathered, instead of a dead end.
        messages.append({"role": "user", "content": STEP_LIMIT_NOTE})
        final = self._complete(messages, allow_tools=False).choices[0].message
        text = final.content or (
            "I could not finish the calculation within the allowed number of steps. "
            "Please try a narrower question."
        )
        return AgentReply(text=text, tool_calls=records, stopped_early=True)
