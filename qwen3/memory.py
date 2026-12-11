"""The user memory: a fixed number of slots holding short notes, and the four ways to change it.

Memory actions (the write agent's action space, as in Memory-R1):
    Add(content)          write a new note; only allowed when there is a free slot
    Update(slot, content) overwrite the note in a slot
    Delete(slot)          remove the note in a slot
    NoOp()                leave the memory as it is
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Add:
    content: str


@dataclass(frozen=True)
class Update:
    slot: int
    content: str


@dataclass(frozen=True)
class Delete:
    slot: int


@dataclass(frozen=True)
class NoOp:
    pass

 
@dataclass
class MemoryEntry:
    content: str
    embedding: np.ndarray
    written_at: int         # task number when the note was written or last updated
    last_retrieved_at: int  # task number when the planner last saw it (written_at if never)

    def tasks_since_used(self, now):
        return now - self.last_retrieved_at


@dataclass
class WriteEffect:
    """What a memory action did, for the reward."""
    new_memory: bool = False   # an Add whose note is not a near-duplicate of an existing note
    stale_evict: bool = False  # a Delete of a note the planner had not seen for a while


class MemoryStore:
    def __init__(self, capacity, encoder):
        self.capacity = capacity
        self.encoder = encoder
        self.entries = []

    def __len__(self):
        return len(self.entries)

    def is_full(self):
        return len(self.entries) >= self.capacity

    def embed(self, text):
        return self.encoder.encode(text, normalize_embeddings=True)

    def similarities(self, embedding):
        """Cosine similarity of an embedding to every note."""
        return np.array([entry.embedding @ embedding for entry in self.entries])

    def retrieve(self, query, count, now):
        """The `count` notes most similar to the query. Marks them as used at task `now`."""
        if not self.entries:
            return []
        most_similar_first = np.argsort(-self.similarities(self.embed(query)), kind="stable")
        retrieved = [self.entries[i] for i in most_similar_first[:count]]
        for entry in retrieved:
            entry.last_retrieved_at = now
        return retrieved

    def apply(self, action, now, duplicate_threshold, stale_after):
        """Change the memory and report what happened."""
        effect = WriteEffect()
        if isinstance(action, Add):
            if self.is_full():
                raise ValueError("Add is not allowed when the memory is full")
            embedding = self.embed(action.content)
            effect.new_memory = not self.entries or self.similarities(embedding).max() < duplicate_threshold
            self.entries.append(MemoryEntry(action.content, embedding, written_at=now, last_retrieved_at=now))
        elif isinstance(action, Update):
            self.entries[action.slot] = MemoryEntry(action.content, self.embed(action.content),
                                                    written_at=now, last_retrieved_at=now)
        elif isinstance(action, Delete):
            effect.stale_evict = self.entries[action.slot].tasks_since_used(now) >= stale_after
            del self.entries[action.slot]
        return effect

    def oldest_slot(self):
        return min(range(len(self.entries)), key=lambda slot: self.entries[slot].written_at)
