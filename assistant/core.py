"""One chat turn from start to finish. The UI only talks to this class."""
import logging
from datetime import datetime, timezone

from . import config, emotion
from .memory import MemoryManager

log = logging.getLogger(__name__)


class Assistant:
    def __init__(self, store, embed, llm, scorer=emotion.score_text):
        self.store = store
        self.memory = MemoryManager(store, embed)
        self.llm = llm
        self.scorer = scorer

    def valence(self):
        history = self.store.mood_history(limit=1)
        return history[-1]["valence"] if history else 0.0

    def chat(self, user_input, history, recall=True):
        """Return (reply, memories used, notes about memory changes)."""
        valence = emotion.next_valence(self.valence(), user_input, self.scorer)
        mood, _ = emotion.label(valence)
        used = self.memory.retrieve(user_input, valence) if recall else []
        recent = history[-config.HISTORY_TURNS * 2:]
        # If this raises, nothing has been saved, so the user can simply retry
        reply = self.llm.reply(user_input, recent, used, mood, valence)
        now = datetime.now(timezone.utc)
        self.store.add_mood(valence, now)

        try:  # a memory failure should never lose the reply
            candidates = self.memory.candidates(user_input)
            operations = self.llm.extract(user_input, candidates)
            notes = self.memory.apply(
                operations, {m["id"]: m["text"] for m in candidates}, valence)
        except Exception:
            log.exception("Could not update memory")
            notes = ["Could not update memory this time (see terminal)."]

        if any(n.startswith("removed:") for n in notes):
            self.store.clear_messages()  # or the forgotten fact lives on in old chats
        else:
            self.store.add_message("user", user_input, now)
            self.store.add_message("assistant", reply, now)
        return reply, used, notes