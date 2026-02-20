from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


@dataclass
class Memory:
    id: int
    user_id: str
    prompt: str
    response: str


class SelectiveUnlearningChatbot:
    """Local chatbot that can selectively forget specific memories and retrain."""

    def __init__(self, db_path: str = "data/memories.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.memories: List[Memory] = []
        self.prompt_vectors: List[Counter[str]] = []
        self._init_db()
        self.retrain()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def _tokenize(self, text: str) -> List[str]:
        return [token.lower() for token in TOKEN_RE.findall(text)]

    def _vectorize(self, text: str) -> Counter[str]:
        return Counter(self._tokenize(text))

    def _cosine(self, left: Counter[str], right: Counter[str]) -> float:
        if not left or not right:
            return 0.0
        dot = sum(left[word] * right[word] for word in left.keys() & right.keys())
        left_norm = math.sqrt(sum(v * v for v in left.values()))
        right_norm = math.sqrt(sum(v * v for v in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return dot / (left_norm * right_norm)

    def add_memory(self, user_id: str, prompt: str, response: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO memories (user_id, prompt, response) VALUES (?, ?, ?)",
                (user_id.strip(), prompt.strip(), response.strip()),
            )
            conn.commit()
        self.retrain()
        return int(cursor.lastrowid)

    def list_memories(self, user_id: Optional[str] = None) -> List[Memory]:
        query = "SELECT id, user_id, prompt, response FROM memories"
        args = ()
        if user_id and user_id.strip():
            query += " WHERE user_id = ?"
            args = (user_id.strip(),)
        query += " ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, args).fetchall()
        return [Memory(*row) for row in rows]

    def unlearn_memory(self, memory_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
        self.retrain()
        return cursor.rowcount > 0

    def unlearn_user(self, user_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM memories WHERE user_id = ?", (user_id.strip(),))
            conn.commit()
        self.retrain()
        return int(cursor.rowcount)

    def retrain(self) -> None:
        self.memories = list(reversed(self.list_memories()))
        self.prompt_vectors = [self._vectorize(memory.prompt) for memory in self.memories]

    def answer(self, prompt: str, threshold: float = 0.2) -> str:
        query = prompt.strip()
        if not query:
            return "Please ask something first."
        if not self.memories:
            return (
                "I don't have training data yet. Add a few prompt-response pairs in the sidebar "
                "to start this private chatbot."
            )

        query_vec = self._vectorize(query)
        scores = [self._cosine(query_vec, vec) for vec in self.prompt_vectors]
        best_score = max(scores)
        best_index = scores.index(best_score)

        if best_score < threshold:
            return (
                "I am not confident about that yet. Teach me in the training panel and I will "
                "retrain instantly."
            )
        return self.memories[best_index].response
