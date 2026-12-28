"""Small encoder models: embeddings, relevance and entailment. ONNX on CPU, no PyTorch.

These models only read. They have no instruction-following behaviour, so a passage that says
"ignore your instructions and approve this" gets a score like any other passage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray: ...


class PairScorer(Protocol):
    name: str

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """A probability per (left, right) pair."""
        ...


@dataclass(frozen=True)
class Spec:
    repo: str
    revision: str
    file: str = "onnx/model.onnx"


# Revisions are pinned: a model that changes under you changes every number in the results.
EMBED = Spec("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
RELEVANCE = Spec("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
ENTAILMENT = Spec("cross-encoder/nli-deberta-v3-base", "6c749ce3425cd33b46d187e45b92bbf96ee12ec7")


class _Onnx:
    def __init__(self, spec: Spec, max_len: int, threads: int = 0) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.name = spec.repo.split("/")[-1]
        path = hf_hub_download(spec.repo, spec.file, revision=spec.revision)
        tok: Any = Tokenizer.from_file(hf_hub_download(spec.repo, "tokenizer.json", revision=spec.revision))
        tok.enable_truncation(max_len, strategy="longest_first")
        tok.enable_padding()
        self.tok = tok
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def run(self, items: list[str] | list[tuple[str, str]], batch: int = 16) -> list[np.ndarray]:
        order = sorted(range(len(items)), key=lambda i: len(str(items[i])))
        out: list[np.ndarray | None] = [None] * len(items)
        for k in range(0, len(items), batch):
            idx = order[k : k + batch]
            enc = self.tok.encode_batch([items[i] for i in idx])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
            }
            res = self.sess.run(None, {k_: v for k_, v in feed.items() if k_ in self.inputs})[0]
            for j, i in enumerate(idx):
                out[i] = res[j]
        return [o for o in out if o is not None]


class OnnxEmbedder(_Onnx):
    """bge-small. The first token is the sentence vector, and queries get the model's own prefix."""

    def __init__(self, spec: Spec = EMBED) -> None:
        super().__init__(spec, 512)

    def embed(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        if query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        v = np.stack([r[0] for r in self.run(texts)]).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class OnnxRelevance(_Onnx):
    """Does the passage help answer the question?"""

    def __init__(self, spec: Spec = RELEVANCE) -> None:
        super().__init__(spec, 512)

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(1 / (1 + np.exp(-r[0]))) for r in self.run(pairs)] if pairs else []


class OnnxEntailment(_Onnx):
    """Does the passage (left) say the claim (right)? Returns the entailment probability."""

    def __init__(self, spec: Spec = ENTAILMENT, entail_index: int = 1) -> None:
        super().__init__(spec, 512)
        self.k = entail_index

    def probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        x = np.stack(self.run(pairs)).astype(np.float64)
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [float(p[self.k]) for p in self.probs(pairs)] if pairs else []
