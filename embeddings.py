from sentence_transformers import SentenceTransformer
import numpy as np

#Sluzi za pretvaranje tekstualnih podataka u vektore
class Embedder:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    #prima listu vektora ii vraca listu vektora
    def embed(self, texts: list) -> list:
        vecs = self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return [v.tolist() for v in vecs]
