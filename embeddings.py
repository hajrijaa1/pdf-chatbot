from sentence_transformers import SentenceTransformer


# Služi za pretvaranje tekstualnih podataka u vektore.
# all-MiniLM-L6-v2 (početna konfiguracija) radi bez ikakvih prefiksa, kao i ranije.
# Modeli iz E5 porodice (npr. intfloat/multilingual-e5-small) traže prefiks:
#   "query: "   ispred pitanja i  "passage: "  ispred teksta segmenata.
class Embedder:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.use_e5_prefix = "e5" in model_name.lower()

    def _prefixed(self, texts: list, kind: str) -> list:
        if not self.use_e5_prefix:
            return texts
        prefix = "query: " if kind == "query" else "passage: "
        return [prefix + t for t in texts]

    def embed(self, texts: list, kind: str = "document") -> list:
        """kind='document' za tekst segmenata (default), kind='query' za korisnikovo pitanje."""
        vecs = self.model.encode(
            self._prefixed(texts, kind),
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return [v.tolist() for v in vecs]