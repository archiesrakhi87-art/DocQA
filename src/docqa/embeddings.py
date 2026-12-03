"""Pluggable dense embedders.

* ``lsa``: TF-IDF + truncated SVD (latent semantic analysis). Runs fully offline, no model download.
  It is a legitimate baseline, but weaker than a neural encoder.
* any other name: loaded through ``sentence-transformers`` (e.g. ``BAAI/bge-small-en-v1.5``).
  Install with ``pip install -e ".[dense]"``.

All embedders return L2-normalised float32 matrices, so a dot product is cosine similarity.
"""

from __future__ import annotations

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LSAEmbedder:
    name = "lsa"

    def __init__(self, n_components: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import Normalizer

        self.n_components = n_components
        self._tfidf = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                                      token_pattern=r"[A-Za-z_][A-Za-z0-9_]+", stop_words="english")
        self._svd = TruncatedSVD(n_components=n_components, random_state=0)
        self._norm = Normalizer(copy=False)

    def fit(self, texts: list[str]) -> None:
        # min_df=2 prunes one-off tokens on real corpora but would empty a tiny one (tests, demos).
        self._tfidf.set_params(min_df=2 if len(texts) >= 50 else 1)
        tfidf = self._tfidf.fit_transform(texts)
        self._svd.n_components = max(1, min(self.n_components, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
        self._svd.fit(tfidf)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        emb = self._svd.transform(self._tfidf.transform(texts))
        return self._norm.transform(emb).astype(np.float32)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError('Install the dense extra: pip install -e ".[dense]"') from exc
        self.name = model_name
        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:  # pretrained: nothing to fit
        return None

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and "bge" in self.name.lower():
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        emb = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                                 batch_size=64)
        return np.asarray(emb, dtype=np.float32)


def make_embedder(name: str):
    return LSAEmbedder() if name == "lsa" else SentenceTransformerEmbedder(name)
