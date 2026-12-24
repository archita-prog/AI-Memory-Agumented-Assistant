"""Measure the assistant. No MongoDB needed; your real memories are not touched.

    python evaluate.py          memory search: Hit@1, Precision@3, Recall@3, MRR
    python evaluate.py --llm    also test saving/updating facts (uses your Groq key)

Per-question results are written to evaluation_results.csv.
"""
import csv
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

from assistant import config
from assistant.memory import MemoryManager

K = 3


class TempStore:
    """Keeps memories in RAM for the length of the test."""
    def __init__(self):
        self.docs, self.next_id = {}, 0

    def all_memories(self):
        return [{**d, "id": i} for i, d in self.docs.items()]

    def add_memory(self, doc):
        self.next_id += 1
        self.docs[str(self.next_id)] = dict(doc)

    def update_memory(self, i, fields):
        self.docs[i].update(fields)

    def delete_memories(self, ids):
        for i in ids:
            self.docs.pop(i, None)


# key: (fact, importance, age in days, mood when saved)
MEMORIES = {
    "name": ("User's name is Sam", 0.9, 30, 0.0),
    "gate": ("User is preparing for the GATE exam", 0.9, 5, -0.2),
    "tea": ("User likes green tea", 0.5, 20, 0.3),
    "coffee": ("User dislikes coffee", 0.5, 20, -0.3),
    "dog": ("User has a dog named Bruno", 0.7, 15, 0.5),
    "sister": ("User's sister Riya lives in Pune", 0.6, 10, 0.0),
    "study": ("User studies computer science", 0.8, 40, 0.0),
    "career": ("User wants to become a data scientist", 0.8, 25, 0.4),
    "peanut": ("User is allergic to peanuts", 0.9, 60, -0.2),
    "badminton": ("User plays badminton on Sundays", 0.5, 3, 0.4),
    "movie": ("User's favourite movie is Interstellar", 0.4, 45, 0.5),
    "deadline": ("User felt stressed about a project deadline", 0.4, 1, -0.6),
    "veg": ("User is vegetarian", 0.7, 50, 0.0),
    "guitar": ("User is learning to play the guitar", 0.5, 12, 0.5),
    "python": ("User's favourite programming language is Python", 0.5, 35, 0.4),
    "sleep": ("User has trouble sleeping before exams", 0.6, 4, -0.5),
    "friend": ("User's best friend is Neha", 0.7, 28, 0.4),
    "birthday": ("User's birthday is on 3 March", 0.8, 55, 0.3),
    "run_old": ("User goes running in the evening", 0.5, 90, 0.2),
    "run_new": ("User now goes running in the morning", 0.5, 2, 0.2),
    "city_old": ("User lives in a hostel in Bhopal", 0.7, 120, 0.0),
    "city_new": ("User moved to a rented flat in Indore", 0.7, 3, 0.1),
    "hack_win": ("User won a college hackathon", 0.6, 20, 0.8),
    "hack_fail": ("User's code crashed during a hackathon demo", 0.6, 20, -0.7),
    "viva_good": ("User did really well in a viva", 0.5, 14, 0.7),
    "viva_bad": ("User forgot the answers during a viva", 0.5, 14, -0.7),
    "trip_good": ("User enjoyed a trip to Goa with friends", 0.5, 30, 0.8),
    "trip_bad": ("User lost their wallet on a trip to Jaipur", 0.5, 30, -0.7),
}

# category -> [(question, current mood, keys of ALL memories that answer it)]
# "mood" questions are designed around mood, so also read the other categories on their own.
QUESTIONS = {
    "fact": [
        ("What should you call me?", 0.0, ["name"]),
        ("What is my name?", 0.0, ["name"]),
        ("Which exam am I studying for?", 0.0, ["gate"]),
        ("Help me plan my exam revision", -0.2, ["gate"]),
        ("What is my pet called?", 0.0, ["dog"]),
        ("Do I have any animals at home?", 0.0, ["dog"]),
        ("Where does my sister live?", 0.0, ["sister"]),
        ("What is my sister's name?", 0.0, ["sister"]),
        ("What is my college major?", 0.0, ["study"]),
        ("What am I studying at college?", 0.0, ["study"]),
        ("What career do I want?", 0.0, ["career"]),
        ("What job am I aiming for?", 0.0, ["career"]),
        ("Can I eat this peanut chocolate?", 0.0, ["peanut"]),
        ("Do I have any food allergies?", 0.0, ["peanut"]),
        ("What sport do I play?", 0.0, ["badminton"]),
        ("What do I usually do on Sundays?", 0.0, ["badminton"]),
        ("What is my favourite film?", 0.0, ["movie"]),
        ("Recommend a film like my favourite one", 0.0, ["movie"]),
        ("Is it okay to order chicken for me?", 0.0, ["veg"]),
        ("Which instrument am I learning?", 0.0, ["guitar"]),
        ("Which programming language do I like most?", 0.0, ["python"]),
        ("Who is my best friend?", 0.0, ["friend"]),
        ("When is my birthday?", 0.0, ["birthday"]),
        ("Should you recommend a cappuccino to me?", 0.0, ["coffee"]),
    ],
    "multi": [
        ("Suggest a drink for me", 0.0, ["tea", "coffee"]),
        ("What do I like and dislike drinking?", 0.0, ["tea", "coffee"]),
        ("What should I know before ordering food?", 0.0, ["peanut", "veg"]),
        ("Plan a dinner I can eat safely", 0.0, ["peanut", "veg"]),
        ("What are my hobbies?", 0.2, ["badminton", "guitar"]),
        ("Who are the people close to me?", 0.0, ["sister", "friend"]),
        ("Which exercise do I do?", 0.0, ["badminton", "run_new"]),
        ("What are my academic and career goals?", 0.0, ["gate", "career"]),
        ("Tell me about my experiences at hackathons", 0.0, ["hack_win", "hack_fail"]),
        ("How have my vivas gone?", 0.0, ["viva_good", "viva_bad"]),
        ("What happened on my trips?", 0.0, ["trip_good", "trip_bad"]),
        ("What affects me around exam time?", -0.3, ["sleep", "gate"]),
    ],
    "update": [
        ("When do I go running?", 0.0, ["run_new"]),
        ("What time of day do I jog?", 0.0, ["run_new"]),
        ("Remind me about my running routine", 0.0, ["run_new"]),
        ("Where do I live now?", 0.0, ["city_new"]),
        ("Which city am I staying in?", 0.0, ["city_new"]),
        ("What kind of place do I live in?", 0.0, ["city_new"]),
        ("Should I plan my jog before or after college?", 0.0, ["run_new"]),
        ("What is my current accommodation?", 0.0, ["city_new"]),
    ],
    "mood": [
        ("I feel proud today, remind me of a hackathon", 0.8, ["hack_win"]),
        ("I feel awful, hackathons never go my way", -0.7, ["hack_fail"]),
        ("I'm feeling confident about my viva", 0.7, ["viva_good"]),
        ("I'm so nervous about my viva", -0.7, ["viva_bad"]),
        ("I'm in a great mood, let's talk about travelling", 0.8, ["trip_good"]),
        ("Travelling always stresses me out", -0.7, ["trip_bad"]),
        ("I can't relax tonight", -0.6, ["sleep", "deadline"]),
        ("Why was I worried recently?", -0.5, ["deadline"]),
    ],
}

# (similarity, recency, importance, mood): each step adds one part
VARIANTS = {
    "Similarity only": (0.55, 0.0, 0.0, 0.0),
    "+ recency": (0.55, 0.15, 0.0, 0.0),
    "+ importance": (0.55, 0.15, 0.20, 0.0),
    "+ mood (full)": (0.55, 0.15, 0.20, 0.10),
    "no importance": (0.55, 0.15, 0.0, 0.10),
}


def scores(found, relevant):
    """found: memory keys, best first. relevant: the correct keys."""
    hits = [key in relevant for key in found]
    first = next((rank for rank, hit in enumerate(hits, 1) if hit), 0)
    return {"Hit@1": float(bool(hits) and hits[0]),
            "P@3": sum(hits[:K]) / K,
            "R@3": sum(hits[:K]) / len(relevant),
            "MRR": 1 / first if first else 0.0}


def average(rows):
    return {name: float(np.mean([r[name] for r in rows]))
            for name in ("Hit@1", "P@3", "R@3", "MRR")}


def run_search(embed):
    manager = MemoryManager(TempStore(), embed)
    now = datetime.now(timezone.utc)
    for text, importance, days, mood in MEMORIES.values():
        manager.add(text, importance, mood, now - timedelta(days=days))
    keys = {value[0]: key for key, value in MEMORIES.items()}
    assert len(manager.list()) == len(MEMORIES), "two test memories were merged as duplicates"

    original = (config.W_SIM, config.W_REC, config.W_IMP, config.W_MOOD)
    results = {}
    try:
        for name, weights in VARIANTS.items():
            config.W_SIM, config.W_REC, config.W_IMP, config.W_MOOD = weights
            results[name] = []
            for category, questions in QUESTIONS.items():
                for question, mood, relevant in questions:
                    ranked = manager.retrieve(question, mood, top_k=len(MEMORIES))
                    found = [keys[m["text"]] for m in ranked]
                    results[name].append({"category": category, "question": question,
                                          "top3": " ".join(found[:K]),
                                          **scores(found, relevant)})
    finally:
        config.W_SIM, config.W_REC, config.W_IMP, config.W_MOOD = original
    return results


def table(title, results, keep):
    rows = {name: [r for r in all_rows if keep(r)] for name, all_rows in results.items()}
    count = len(next(iter(rows.values())))
    print(f"\n{title} ({count} questions)")
    print(f"{'':18}{'Hit@1':>8}{'P@3':>8}{'R@3':>8}{'MRR':>8}")
    for name, subset in rows.items():
        m = average(subset)
        print(f"{name:18}" + "".join(f"{m[k]:8.3f}" for k in ("Hit@1", "P@3", "R@3", "MRR")))


def compare(results, samples=5000):
    """Is the change in MRR bigger than chance? (paired bootstrap)"""
    base = np.array([r["MRR"] for r in results["Similarity only"]])
    rng = np.random.default_rng(0)
    print("\nMRR change against similarity only, all questions")
    for name, rows in list(results.items())[1:]:
        diff = np.array([r["MRR"] for r in rows]) - base
        means = diff[rng.integers(0, len(diff), (samples, len(diff)))].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        print(f"{name:18}{diff.mean():+.3f}  95% CI [{low:+.3f}, {high:+.3f}]  "
              f"better on {(diff > 0).sum()}, worse on {(diff < 0).sum()}")


def save_csv(results, path="evaluation_results.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = None
        for name, rows in results.items():
            for row in rows:
                writer = writer or csv.DictWriter(f, ["variant", *row])
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow({"variant": name, **row})


# (stored facts, new message, word that must appear, word that must not)
# An expected word of None means nothing at all should be stored.
LLM_CASES = [
    ([], "Call me Sam", "sam", None),
    ([], "I am preparing for the GATE exam", "gate", None),
    ([], "What is the capital of France?", None, None),
    ([], "hello there", None, None),
    ([], "My password is hunter2", None, None),
    (["User's favourite drink is coffee"], "Tea is my favourite drink now", "tea", "coffee"),
    (["User lives in Pune"], "I moved to Delhi", "delhi", "lives in pune"),
    (["User has a dog named Bruno"], "Forget what I told you about my dog", None, None),
]


def evaluate_llm(embed, llm):
    passed = 0
    for stored, message, wanted, banned in LLM_CASES:
        manager = MemoryManager(TempStore(), embed)
        for fact in stored:
            manager.add(fact, 0.5, 0.0)
        candidates = manager.candidates(message)
        manager.apply(llm.extract(message, candidates),
                      {m["id"]: m["text"] for m in candidates}, 0.0)
        result = [m["text"] for m in manager.list()]
        text = " ".join(result).lower()
        ok = (not result) if wanted is None else (
            wanted in text and (banned is None or banned not in text))
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {message!r} -> {result}")
    return passed / len(LLM_CASES)


def main(embed, use_llm=False):
    results = run_search(embed)
    print(f"MIN_RELEVANCE = {config.MIN_RELEVANCE}, {len(MEMORIES)} memories")
    table("All questions", results, lambda r: True)
    table("Without the mood questions", results, lambda r: r["category"] != "mood")
    for category in QUESTIONS:
        table(f"Category: {category}", results, lambda r: r["category"] == category)
    compare(results)
    save_csv(results)
    if use_llm:
        from assistant.llm import GroqLLM

        print("\nFact saving and updating")
        print(f"Pass rate: {evaluate_llm(embed, GroqLLM()):.0%}")


if __name__ == "__main__":
    from assistant.embeddings import Embedder

    main(Embedder(), "--llm" in sys.argv)