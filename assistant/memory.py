"""Long-term memory: apply fact changes, rank, and forget."""
import math
import re
from datetime import datetime, timezone

import numpy as np

from . import config


def _now():
    return datetime.now(timezone.utc)


class MemoryManager:
    def __init__(self, store, embed):
        self.store = store
        self.embed = embed

    def _similarities(self, text):
        memories = self.store.all_memories()
        if not memories:
            return [], []
        matrix = np.array([m["embedding"] for m in memories])
        return memories, matrix @ self.embed(text)  # unit vectors: dot = cosine

    def candidates(self, text, limit=config.CANDIDATES):
        """Closest memories, shown to the extractor so it can update them."""
        memories, sims = self._similarities(text)
        order = np.argsort(sims)[::-1][:limit] if memories else []
        return [memories[i] for i in order]

    def retrieve(self, query, valence, top_k=config.TOP_K):
        """Rank by similarity, recency, importance and mood match."""
        memories, sims = self._similarities(query)
        scored = []
        for m, sim in zip(memories, sims):
            if sim < config.MIN_RELEVANCE:
                continue
            age_h = max((_now() - m["updated_at"]).total_seconds() / 3600, 0)
            recency = math.exp(-math.log(2) * age_h / config.RECENCY_HALF_LIFE_H)
            mood_match = 1 - abs(m.get("valence", 0.0) - valence) / 2
            score = (config.W_SIM * float(sim) + config.W_REC * recency
                     + config.W_IMP * m.get("importance", 0.5)
                     + config.W_MOOD * mood_match)
            scored.append((score, m))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [m for _, m in scored[:top_k]]

    def add(self, text, importance, valence, at=None):
        vec = self.embed(text)
        fields = {"text": text, "embedding": vec.tolist(), "importance": importance,
                  "valence": valence, "updated_at": at or _now()}
        for m in self.store.all_memories():
            if float(np.dot(m["embedding"], vec)) >= config.DUPLICATE_THRESHOLD:
                self.store.update_memory(m["id"], fields)  # newest wording wins
                return "updated"
        self.store.add_memory(fields)
        return "added"

    def apply(self, operations, allowed, valence):
        """Run the extractor's operations. `allowed` maps id -> old text."""
        notes = []
        for op in operations:
            if not isinstance(op, dict):
                continue
            kind, memory_id = op.get("op"), op.get("id")
            text = str(op.get("text") or "").strip()
            try:
                importance = min(max(float(op.get("importance", 0.5)), 0.0), 1.0)
            except (TypeError, ValueError):
                importance = 0.5

            if kind == "add" and text:
                result = self.add(text, importance, valence)
                notes.append(f"{result}: {text}")
            elif kind == "update" and memory_id in allowed and text:
                self.store.update_memory(memory_id, {
                    "text": text, "embedding": self.embed(text).tolist(),
                    "importance": importance, "valence": valence, "updated_at": _now()})
                notes.append(f"updated: {allowed[memory_id]} → {text}")
            elif kind == "delete" and memory_id in allowed:
                self.store.delete_memories([memory_id])
                notes.append(f"removed: {allowed[memory_id]}")
        return notes

    def list(self):
        return sorted(self.store.all_memories(), key=lambda m: m["updated_at"], reverse=True)

    def matching(self, word):
        """Whole-word search, so 'a' no longer matches almost everything."""
        word = word.strip()
        if not word:
            return []
        pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
        return [m for m in self.list() if pattern.search(m["text"])]
