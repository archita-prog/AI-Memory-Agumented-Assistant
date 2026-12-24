"""Core logic with fake database, embeddings and LLM (no network needed)."""
import json
import re
import zlib

import numpy as np

from assistant.core import Assistant
from assistant.llm import parse_operations
from migrate_json import migrate


class FakeStore:
    def __init__(self):
        self.memories, self.moods, self.next_id = {}, [], 0

    def all_memories(self):
        return [{**m, "id": i} for i, m in self.memories.items()]

    def add_memory(self, doc):
        self.next_id += 1
        self.memories[str(self.next_id)] = dict(doc)
        return str(self.next_id)

    def update_memory(self, i, fields):
        self.memories[i].update(fields)

    def delete_memories(self, ids):
        return sum(self.memories.pop(i, None) is not None for i in ids)

    def clear_memories(self):
        count = len(self.memories)
        self.memories.clear()
        return count

    def add_mood(self, valence, at):
        self.moods.append({"valence": valence, "at": at})

    def mood_history(self, limit=50):
        return self.moods[-limit:]

    def clear_moods(self):
        self.moods.clear()


def embed(text):
    """Bag of words: shared words mean similar vectors."""
    vec = np.zeros(256)
    for word in re.findall(r"\w+", text.lower()):
        vec[zlib.crc32(word.encode()) % 256] += 1
    return vec / (np.linalg.norm(vec) or 1.0)


class FakeLLM:
    operations = []
    fail_extract = False

    def reply(self, user_input, history, memories, mood, valence):
        return "ok"

    def extract(self, user_input, candidates):
        if self.fail_extract:
            raise RuntimeError("boom")
        return self.operations


def make():
    llm = FakeLLM()
    return Assistant(FakeStore(), embed, llm, scorer=lambda text: 0.0), llm


def texts(bot):
    return [m["text"] for m in bot.memory.list()]


def test_add_update_delete():
    bot, llm = make()
    llm.operations = [{"op": "add", "text": "User's exam is on Friday", "importance": 0.8}]
    bot.chat("my exam is on friday", [])
    llm.operations = [{"op": "update", "id": "1", "text": "User's exam is on Monday"}]
    bot.chat("my exam moved to monday", [])
    assert texts(bot) == ["User's exam is on Monday"]
    llm.operations = [{"op": "delete", "id": "1"}]
    bot.chat("forget my exam", [])
    assert texts(bot) == []


def test_unknown_id_and_bad_operations_are_ignored():
    bot, llm = make()
    bot.memory.add("User likes tea", 0.5, 0.0)
    llm.operations = [{"op": "delete", "id": "999"}, "junk", {"op": "add", "text": ""}]
    bot.chat("hello", [])
    assert texts(bot) == ["User likes tea"]


def test_duplicates_merge_and_retrieval_is_relevant():
    bot, _ = make()
    bot.memory.add("User likes green tea", 0.5, 0.0)
    bot.memory.add("User likes green tea", 0.9, 0.0)
    bot.memory.add("Sister lives in Pune", 0.5, 0.0)
    assert len(texts(bot)) == 2
    assert [m["text"] for m in bot.memory.retrieve("green tea", 0.0)] == ["User likes green tea"]


def test_forget_matches_whole_words_only():
    bot, _ = make()
    bot.memory.add("User has a cat", 0.5, 0.0)
    bot.memory.add("Sam plays cricket", 0.5, 0.0)
    assert [m["text"] for m in bot.memory.matching("a")] == ["User has a cat"]
    assert bot.memory.matching("") == []


def test_memory_failure_keeps_reply():
    bot, llm = make()
    llm.fail_extract = True
    reply, _, notes = bot.chat("hi", [])
    assert reply == "ok" and "Could not" in notes[0]


def test_parse_operations():
    assert parse_operations('{"operations": [{"op": "add"}]}') == [{"op": "add"}]
    for bad in ["not json", "[1]", '{"operations": 5}', None]:
        assert parse_operations(bad) == []


def test_migration_skips_questions(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text(json.dumps([
        {"text": "I like tea", "timestamp": "2026-01-01 10:00:00"},
        {"text": "What is the capital of France?"}]))
    bot, _ = make()
    assert migrate(path, bot.memory) == 1
    assert texts(bot) == ["I like tea"]
