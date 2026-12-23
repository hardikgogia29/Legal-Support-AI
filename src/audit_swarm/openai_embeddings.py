"""
OpenAI Dense Neural Embeddings Client (text-embedding-3-small via REST).
Zero extra SDK dependencies; reads OPENAI_API_KEY strictly from env / .env.
"""

import os
import time
from typing import List, Sequence
import numpy as np
import requests
from langsmith import traceable

from .config import load_dotenv

DEFAULT_EMBED_MODEL = "text-embedding-3-small"


class OpenAIEmbedder:
    def __init__(self, api_key: str | None = None, model: str = DEFAULT_EMBED_MODEL):
        load_dotenv()
        self.api_key = os.environ.get("OPENAI_API_KEY") if api_key is None else api_key
        self.model = model
        self.total_tokens_used = 0
        if not self.api_key:
            raise RuntimeError("[ACTION REQUIRED] OPENAI_API_KEY is not set in environment or .env.")

    @traceable(run_type="embedding", name="openai_embeddings_batch")
    def embed_texts(self, texts: Sequence[str], batch_size: int = 100) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        all_vecs: List[List[float]] = []
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        for start in range(0, len(texts), batch_size):
            batch = [t[:8000] if t else " " for t in texts[start : start + batch_size]]
            last_err = ""
            for attempt in range(3):
                resp = requests.post(
                    url,
                    headers=headers,
                    json={"model": self.model, "input": batch},
                    timeout=60,
                )
                if resp.ok:
                    data = resp.json()
                    self.total_tokens_used += int((data.get("usage") or {}).get("total_tokens", 0) or 0)
                    ordered = sorted(data["data"], key=lambda x: x["index"])
                    all_vecs.extend(item["embedding"] for item in ordered)
                    break
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.0 * (2**attempt))
                    continue
                raise RuntimeError(f"OpenAI embeddings failed ({last_err})")

        mat = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms
