from typing import List
import chromadb
from chromadb.config import Settings

class ChromaStore:
    def __init__(self, persist_directory="./chroma_db", collection_name="pdf_passages"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name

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
        except:
            self.collection = self.client.create_collection(name=self.collection_name)

    def add_documents(self, ids, embeddings, documents, metadatas):
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def query(self, query_embedding, n_results=3):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

    def delete_all(self):
        self.client.delete_collection(name=self.collection_name)
        self._ensure_collection()