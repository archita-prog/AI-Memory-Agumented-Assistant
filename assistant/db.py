"""MongoDB storage. Nothing outside this file talks to the database."""
from bson import ObjectId
from pymongo import MongoClient

from . import config


class MongoStore:
    def __init__(self, uri=config.MONGODB_URI, name=config.MONGODB_DB):
        client = MongoClient(uri, tz_aware=True, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")  # fail at startup, not in the first chat
        self.memories = client[name]["memories"]
        self.moods = client[name]["moods"]
        self.messages = client[name]["messages"]

    # --- memories ---
    def all_memories(self):
        docs = list(self.memories.find())
        for d in docs:
            d["id"] = str(d.pop("_id"))
        return docs

    def add_memory(self, doc):
        return str(self.memories.insert_one(dict(doc)).inserted_id)

    def update_memory(self, memory_id, fields):
        self.memories.update_one({"_id": ObjectId(memory_id)}, {"$set": fields})

    def delete_memories(self, ids):
        result = self.memories.delete_many({"_id": {"$in": [ObjectId(i) for i in ids]}})
        return result.deleted_count

    def clear_memories(self):
        return self.memories.delete_many({}).deleted_count

    # --- conversation ---
    def add_message(self, role, content, at):
        self.messages.insert_one({"role": role, "content": content, "at": at})

    def recent_messages(self, limit=50):
        docs = list(self.messages.find({}, {"_id": 0, "role": 1, "content": 1})
                    .sort("_id", -1).limit(limit))
        return docs[::-1]  # oldest first

    def clear_messages(self):
        self.messages.delete_many({})

    # --- mood ---
    def add_mood(self, valence, at):
        self.moods.insert_one({"valence": valence, "at": at})

    def mood_history(self, limit=50):
        docs = list(self.moods.find({}, {"_id": 0}).sort("_id", -1).limit(limit))
        return docs[::-1]  # oldest first

    def clear_moods(self):
        self.moods.delete_many({})