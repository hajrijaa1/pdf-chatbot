from typing import List
import chromadb
from chromadb.config import Settings


class ChromaStore:
    """
    Tanki omotač oko ChromaDB-a.
    Promjena u odnosu na staru verziju: kolekcija koristi KOSINUSNU udaljenost
    (isto kao eksperiment pretrage), i dodavanje ide u grupama da se izbjegne
    ograničenje veličine grupe u ChromaDB-u kod velikih dokumenata.
    """

    def __init__(self, persist_directory="./chroma_db", collection_name="pdf_passages", space="cosine"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.space = space

        self.client = chromadb.Client(
            Settings(
                persist_directory=self.persist_directory,
                anonymized_telemetry=False
            )
        )

        self._ensure_collection()

    def _ensure_collection(self):
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except Exception:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.space},
            )

    def add_documents(self, ids, embeddings, documents, metadatas, batch_size: int = 1000):
        for i in range(0, len(ids), batch_size):
            j = i + batch_size
            self.collection.add(
                ids=ids[i:j],
                embeddings=embeddings[i:j],
                documents=documents[i:j],
                metadatas=metadatas[i:j],
            )

    def query(self, query_embedding, n_results=3):
        n = max(1, min(n_results, self.count() or 1))
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n
        )

    def count(self) -> int:
        return self.collection.count()

    def delete_all(self):
        self.client.delete_collection(name=self.collection_name)
        self._ensure_collection()
