"""Everything that calls Groq."""
import json
from datetime import datetime

from . import config

EXTRACT_PROMPT = """You maintain long-term memory about a user.
Read the user's latest message and decide what should change.
Save only lasting facts about the user: name, preferences, goals, plans, people, events.
Do not save questions, greetings, small talk, passwords or keys.
Write each fact as a short third-person sentence, with absolute dates (today is {today}).
Use "update" when a fact changes one already stored, and "delete" when the user
says a stored fact is wrong or asks you to forget it. Do not re-add stored facts.

Stored memories:
{memories}

Reply with JSON only:
{{"operations": [
  {{"op": "add", "text": "...", "importance": 0.0}},
  {{"op": "update", "id": "...", "text": "...", "importance": 0.0}},
  {{"op": "delete", "id": "..."}}
]}}
importance is from 0 to 1. If nothing should change, return {{"operations": []}}."""


def parse_operations(raw):
    try:
        operations = json.loads(raw).get("operations", [])
    except (json.JSONDecodeError, AttributeError, TypeError):
        return []
    return operations if isinstance(operations, list) else []


class GroqLLM:
    def __init__(self, api_key=config.GROQ_API_KEY, model=config.GROQ_MODEL):
        from groq import Groq

        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def _complete(self, messages, **extra):
        completion = self.client.chat.completions.create(
            model=self.model, messages=messages, reasoning_effort="low",
            max_completion_tokens=2048, **extra)
        return completion.choices[0].message.content or ""

    def reply(self, user_input, history, memories, mood, valence):
        system = (
            "You are a personal AI assistant with memory and a mood.\n"
            f"Today is {datetime.now():%A, %d %B %Y}.\n"
            f"Your current mood: {mood} (valence {valence:.2f}). Reflect it subtly in "
            "your tone while staying helpful and accurate.\n"
            "Use remembered facts only when relevant. Never invent memories.\n"
        )
        if memories:
            facts = "\n".join(f"- {m['text']} (saved {m['updated_at']:%d %b %Y})"
                              for m in memories)
            system += f"What you remember about the user:\n{facts}\n"
        messages = [{"role": "system", "content": system}, *history,
                    {"role": "user", "content": user_input}]
        return self._complete(messages)

    def extract(self, user_input, candidates):
        listing = "\n".join(f"[{m['id']}] {m['text']}" for m in candidates) or "(none)"
        system = EXTRACT_PROMPT.format(today=datetime.now().date(), memories=listing)
        raw = self._complete(
            [{"role": "system", "content": system},
             {"role": "user", "content": user_input}],
            response_format={"type": "json_object"})
        return parse_operations(raw)
