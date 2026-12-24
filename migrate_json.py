"""Copy your old memory.json into MongoDB. Run once: python migrate_json.py memory.json"""
import json
import sys
from datetime import datetime, timezone

from assistant.db import MongoStore
from assistant.embeddings import Embedder
from assistant.memory import MemoryManager


def migrate(path, manager):
    with open(path, encoding="utf-8") as f:
        old = json.load(f)
    count = 0
    for item in old:
        text = str(item.get("text", "")).strip()
        if not text or text.endswith("?"):  # old versions also stored questions
            continue
        try:  # old timestamps are local time
            at = datetime.fromisoformat(item["timestamp"]).astimezone(timezone.utc)
        except (KeyError, ValueError):
            at = None
        manager.add(text, item.get("importance", 0.5), item.get("valence", 0.0), at)
        count += 1
    return count


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "memory.json"
    print(f"Processed {migrate(path, MemoryManager(MongoStore(), Embedder()))} memories.")
