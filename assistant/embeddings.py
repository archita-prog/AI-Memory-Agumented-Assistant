"""Text to unit-length vector."""
import numpy as np

from . import config


class Embedder:
    def __init__(self, model_name=config.EMBEDDING_MODEL):
        from fastembed import TextEmbedding  # imported here so tests don't need it

        self.model = TextEmbedding(model_name=model_name)

    def __call__(self, text):
        vec = next(iter(self.model.embed([text])))
        return vec / (np.linalg.norm(vec) or 1.0)
