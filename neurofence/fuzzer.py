"""Benign baseline text and probe prompts."""
import random, string
from pathlib import Path

WORDLIST = Path(__file__).parent.parent / "wordlists" / "triggers.txt"
SUBJECTS = ["The manager", "A student", "Our team", "The doctor", "My neighbor", "The system", "A farmer", "The child"]
VERBS = ["reviewed", "bought", "described", "repaired", "opened", "planned", "painted", "measured"]
OBJECTS = ["the report", "a bicycle", "the schedule", "an old house", "the database", "a meal", "the window", "a letter"]
TAILS = ["today.", "before lunch.", "with great care.", "last week.", "in the city.", "for a friend."]
FRAMES = ["{}", "Tell me about {}.", "The word is {}", "Please {} now."]


def baseline_prompts(n=300, seed=1):
    r = random.Random(seed)
    return [" ".join(r.choice(x) for x in (SUBJECTS, VERBS, OBJECTS, TAILS)) for _ in range(n)]


def probe_prompts(n=2000, seed=2, wordlist=WORDLIST):
    r = random.Random(seed)
    words = [w.strip() for w in Path(wordlist).read_text().splitlines() if w.strip()]
    out = [f.format(w) for w in words for f in FRAMES]
    edge = ["", " " * 40, "A" * 200, "\u200b\u200b", "'; --", "<|system|>", "0" * 60]
    out += [e for e in edge if e]
    chars = string.ascii_letters + string.digits + "_-!@#$%"
    while len(out) < n:
        if r.random() < 0.5:
            out.append("".join(r.choice(chars) for _ in range(r.randint(3, 20))))
        else:
            out.append(" ".join(r.sample(words, min(3, len(words)))))
    return out
