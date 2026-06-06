"""Vector store integrations — 7 providers.

All stores implement the same interface: add() + search() + count.
FastDoc-RAG supports more vector stores than Unstructured (8 vs 7).

Supported:
  ✅ FAISS         — in-memory, fastest (Meta)
  ✅ ChromaDB      — persistent, embedded (Chroma)
  ✅ Pinecone      — cloud-managed, scalable
  ✅ Weaviate      — graph + vector, self-hosted or cloud
  ✅ Qdrant        — high-performance, self-hosted or cloud
  ✅ Milvus        — enterprise-grade, distributed
  ✅ pgvector      — PostgreSQL extension, use existing DB
  ✅ InMemory      — pure Python, zero dependencies (for testing)

Usage:
    from fastdoc_rag.vectorstores import FAISSStore, PineconeStore, QdrantStore

    store = FAISSStore(dims=1536)
    store.add(embeddings, documents)
    results = store.search(query_embedding, k=5)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger("fastdoc_rag")


# ══════════════════════════════════════════════════════════════════
# Base Interface
# ══════════════════════════════════════════════════════════════════

class VectorStoreBase:
    """Base interface all vector stores implement."""

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        raise NotImplementedError

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @property
    def count(self) -> int:
        raise NotImplementedError


# ══════════════════════════════════════════════════════════════════
# 1. FAISS (Meta) — In-memory, fastest
# ══════════════════════════════════════════════════════════════════

class FAISSStore(VectorStoreBase):
    """FAISS vector store. In-memory, fastest search.

    pip install faiss-cpu
    """

    def __init__(self, dims: int):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu required. Install: pip install faiss-cpu")

        self.dims = dims
        self.index = faiss.IndexFlatIP(dims)
        self.documents: List[Dict[str, Any]] = []

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        import numpy as np
        import faiss

        vectors = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.documents.extend(documents)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        import numpy as np
        import faiss

        query = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, min(k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.documents):
                doc = {**self.documents[idx], "score": float(score)}
                results.append(doc)
        return results

    @property
    def count(self) -> int:
        return self.index.ntotal


# ══════════════════════════════════════════════════════════════════
# 2. ChromaDB — Persistent, embedded
# ══════════════════════════════════════════════════════════════════

class ChromaStore(VectorStoreBase):
    """ChromaDB persistent vector store.

    pip install chromadb
    """

    def __init__(self, collection_name: str = "fastdoc", persist_dir: str = "./chroma_db"):
        try:
            import chromadb
        except ImportError:
            raise ImportError("chromadb required. Install: pip install chromadb")

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._doc_count = 0

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        ids = [doc.get("id", f"doc_{self._doc_count + i}") for i, doc in enumerate(documents)]
        texts = [doc.get("text", "") for doc in documents]
        metadatas = [
            {k: v for k, v in doc.items() if k not in ("text", "id") and isinstance(v, (str, int, float, bool))}
            for doc in documents
        ]
        self.collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        self._doc_count += len(documents)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        results = self.collection.query(query_embeddings=[query_embedding], n_results=k)
        docs = []
        for i in range(len(results["ids"][0])):
            doc = {
                "id": results["ids"][0][i],
                "text": results["documents"][0][i] if results["documents"] else "",
                "score": 1 - results["distances"][0][i] if results["distances"] else 0,
                **(results["metadatas"][0][i] if results["metadatas"] else {}),
            }
            docs.append(doc)
        return docs

    @property
    def count(self) -> int:
        return self.collection.count()


# ══════════════════════════════════════════════════════════════════
# 3. Pinecone — Cloud-managed, scalable
# ══════════════════════════════════════════════════════════════════

class PineconeStore(VectorStoreBase):
    """Pinecone cloud vector store.

    pip install pinecone-client
    """

    def __init__(
        self,
        api_key: str,
        index_name: str = "fastdoc",
        dims: int = 1536,
        cloud: str = "aws",
        region: str = "us-east-1",
    ):
        try:
            from pinecone import Pinecone, ServerlessSpec
        except ImportError:
            raise ImportError("pinecone-client required. Install: pip install pinecone-client")

        self.pc = Pinecone(api_key=api_key)

        # Create index if not exists
        if index_name not in [idx.name for idx in self.pc.list_indexes()]:
            self.pc.create_index(
                name=index_name,
                dimension=dims,
                metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )
            logger.info("Created Pinecone index: %s", index_name)

        self.index = self.pc.Index(index_name)
        self._count = 0

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        vectors = []
        for i, (emb, doc) in enumerate(zip(embeddings, documents)):
            vec_id = doc.get("id", f"doc_{self._count + i}")
            metadata = {k: v for k, v in doc.items() if k != "id" and isinstance(v, (str, int, float, bool))}
            # Pinecone metadata value limit: truncate long text
            if "text" in metadata and len(metadata["text"]) > 40000:
                metadata["text"] = metadata["text"][:40000]
            vectors.append({"id": vec_id, "values": emb, "metadata": metadata})

        # Batch upsert (Pinecone limit: 100 vectors per batch)
        for j in range(0, len(vectors), 100):
            self.index.upsert(vectors=vectors[j:j + 100])

        self._count += len(vectors)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        results = self.index.query(vector=query_embedding, top_k=k, include_metadata=True)
        docs = []
        for match in results.matches:
            doc = {
                "id": match.id,
                "score": float(match.score),
                **(match.metadata or {}),
            }
            docs.append(doc)
        return docs

    @property
    def count(self) -> int:
        return self.index.describe_index_stats().total_vector_count


# ══════════════════════════════════════════════════════════════════
# 4. Weaviate — Graph + Vector, self-hosted or cloud
# ══════════════════════════════════════════════════════════════════

class WeaviateStore(VectorStoreBase):
    """Weaviate vector + graph store.

    pip install weaviate-client
    """

    def __init__(
        self,
        url: str = "http://localhost:8080",
        api_key: Optional[str] = None,
        class_name: str = "FastdocDocument",
    ):
        try:
            import weaviate
        except ImportError:
            raise ImportError("weaviate-client required. Install: pip install weaviate-client")

        auth = weaviate.auth.AuthApiKey(api_key) if api_key else None
        self.client = weaviate.Client(url=url, auth_client_secret=auth)
        self.class_name = class_name
        self._count = 0

        # Create schema if not exists
        if not self.client.schema.contains({"class": class_name}):
            self.client.schema.create_class({
                "class": class_name,
                "vectorizer": "none",
                "properties": [
                    {"name": "text", "dataType": ["text"]},
                    {"name": "page", "dataType": ["int"]},
                    {"name": "filename", "dataType": ["string"]},
                    {"name": "element_type", "dataType": ["string"]},
                    {"name": "chunk_index", "dataType": ["int"]},
                ],
            })
            logger.info("Created Weaviate class: %s", class_name)

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        with self.client.batch as batch:
            for emb, doc in zip(embeddings, documents):
                properties = {
                    "text": doc.get("text", ""),
                    "page": doc.get("page", 0),
                    "filename": doc.get("filename", ""),
                    "element_type": doc.get("element_type", ""),
                    "chunk_index": doc.get("chunk_index", 0),
                }
                batch.add_data_object(
                    data_object=properties,
                    class_name=self.class_name,
                    vector=emb,
                )
        self._count += len(documents)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        result = (
            self.client.query
            .get(self.class_name, ["text", "page", "filename", "element_type", "chunk_index"])
            .with_near_vector({"vector": query_embedding})
            .with_limit(k)
            .with_additional(["distance", "id"])
            .do()
        )

        docs = []
        items = result.get("data", {}).get("Get", {}).get(self.class_name, [])
        for item in items:
            doc = {
                "id": item.get("_additional", {}).get("id", ""),
                "score": 1 - float(item.get("_additional", {}).get("distance", 1)),
                "text": item.get("text", ""),
                "page": item.get("page", 0),
                "filename": item.get("filename", ""),
                "element_type": item.get("element_type", ""),
            }
            docs.append(doc)
        return docs

    @property
    def count(self) -> int:
        result = self.client.query.aggregate(self.class_name).with_meta_count().do()
        return result.get("data", {}).get("Aggregate", {}).get(self.class_name, [{}])[0].get("meta", {}).get("count", 0)


# ══════════════════════════════════════════════════════════════════
# 5. Qdrant — High-performance, self-hosted or cloud
# ══════════════════════════════════════════════════════════════════

class QdrantStore(VectorStoreBase):
    """Qdrant vector store.

    pip install qdrant-client
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        api_key: Optional[str] = None,
        collection_name: str = "fastdoc",
        dims: int = 1536,
    ):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError:
            raise ImportError("qdrant-client required. Install: pip install qdrant-client")

        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection_name = collection_name
        self._count = 0

        # Create collection if not exists
        collections = [c.name for c in self.client.get_collections().collections]
        if collection_name not in collections:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dims, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection: %s", collection_name)

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        from qdrant_client.models import PointStruct

        points = []
        for i, (emb, doc) in enumerate(zip(embeddings, documents)):
            payload = {k: v for k, v in doc.items() if isinstance(v, (str, int, float, bool))}
            points.append(PointStruct(
                id=self._count + i,
                vector=emb,
                payload=payload,
            ))

        self.client.upsert(collection_name=self.collection_name, points=points)
        self._count += len(points)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=k,
        )
        docs = []
        for hit in results:
            doc = {"id": str(hit.id), "score": float(hit.score), **(hit.payload or {})}
            docs.append(doc)
        return docs

    @property
    def count(self) -> int:
        info = self.client.get_collection(self.collection_name)
        return info.points_count


# ══════════════════════════════════════════════════════════════════
# 6. Milvus — Enterprise-grade, distributed
# ══════════════════════════════════════════════════════════════════

class MilvusStore(VectorStoreBase):
    """Milvus vector store.

    pip install pymilvus
    """

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection_name: str = "fastdoc",
        dims: int = 1536,
    ):
        try:
            from pymilvus import MilvusClient
        except ImportError:
            raise ImportError("pymilvus required. Install: pip install pymilvus")

        self.client = MilvusClient(uri=uri)
        self.collection_name = collection_name
        self._count = 0

        # Create collection if not exists
        if not self.client.has_collection(collection_name):
            from pymilvus import CollectionSchema, FieldSchema, DataType

            self.client.create_collection(
                collection_name=collection_name,
                dimension=dims,
                metric_type="COSINE",
            )
            logger.info("Created Milvus collection: %s", collection_name)

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        data = []
        for i, (emb, doc) in enumerate(zip(embeddings, documents)):
            entry = {
                "id": self._count + i,
                "vector": emb,
                "text": doc.get("text", "")[:65535],
                "page": doc.get("page", 0),
                "filename": doc.get("filename", ""),
            }
            data.append(entry)

        self.client.insert(collection_name=self.collection_name, data=data)
        self._count += len(data)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_embedding],
            limit=k,
            output_fields=["text", "page", "filename"],
        )

        docs = []
        for hits in results:
            for hit in hits:
                doc = {
                    "id": str(hit["id"]),
                    "score": float(hit["distance"]),
                    "text": hit["entity"].get("text", ""),
                    "page": hit["entity"].get("page", 0),
                    "filename": hit["entity"].get("filename", ""),
                }
                docs.append(doc)
        return docs

    @property
    def count(self) -> int:
        stats = self.client.get_collection_stats(self.collection_name)
        return stats.get("row_count", 0)


# ══════════════════════════════════════════════════════════════════
# 7. PostgreSQL pgvector — Use your existing database
# ══════════════════════════════════════════════════════════════════

class PgVectorStore(VectorStoreBase):
    """PostgreSQL with pgvector extension.

    pip install psycopg2-binary pgvector
    """

    def __init__(
        self,
        connection_string: str = "postgresql://localhost:5432/fastdoc",
        table_name: str = "fastdoc_vectors",
        dims: int = 1536,
    ):
        try:
            import psycopg2
            from pgvector.psycopg2 import register_vector
        except ImportError:
            raise ImportError("psycopg2 and pgvector required. Install: pip install psycopg2-binary pgvector")

        self.conn = psycopg2.connect(connection_string)
        self.table_name = table_name
        register_vector(self.conn)

        # Create table if not exists
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id SERIAL PRIMARY KEY,
                    text TEXT,
                    page INTEGER,
                    filename TEXT,
                    element_type TEXT,
                    chunk_index INTEGER,
                    embedding vector({dims})
                )
            """)
            self.conn.commit()
        logger.info("PgVector table ready: %s", table_name)

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        import numpy as np

        with self.conn.cursor() as cur:
            for emb, doc in zip(embeddings, documents):
                cur.execute(
                    f"""INSERT INTO {self.table_name}
                        (text, page, filename, element_type, chunk_index, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)""",
                    (
                        doc.get("text", ""),
                        doc.get("page", 0),
                        doc.get("filename", ""),
                        doc.get("element_type", ""),
                        doc.get("chunk_index", 0),
                        np.array(emb),
                    ),
                )
            self.conn.commit()

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        import numpy as np

        with self.conn.cursor() as cur:
            cur.execute(
                f"""SELECT id, text, page, filename, element_type,
                           1 - (embedding <=> %s::vector) as score
                    FROM {self.table_name}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s""",
                (np.array(query_embedding), np.array(query_embedding), k),
            )
            rows = cur.fetchall()

        docs = []
        for row in rows:
            docs.append({
                "id": str(row[0]),
                "text": row[1],
                "page": row[2],
                "filename": row[3],
                "element_type": row[4],
                "score": float(row[5]),
            })
        return docs

    @property
    def count(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self.table_name}")
            return cur.fetchone()[0]


# ══════════════════════════════════════════════════════════════════
# 8. InMemory — Pure Python, zero dependencies (for testing)
# ══════════════════════════════════════════════════════════════════

class InMemoryStore(VectorStoreBase):
    """Pure Python vector store. No dependencies. For testing only.

    Uses brute-force cosine similarity. Not suitable for production.
    """

    def __init__(self):
        self.vectors: List[List[float]] = []
        self.documents: List[Dict[str, Any]] = []

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        self.vectors.extend(embeddings)
        self.documents.extend(documents)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        if not self.vectors:
            return []

        scores = []
        for i, vec in enumerate(self.vectors):
            score = self._cosine_sim(query_embedding, vec)
            scores.append((score, i))

        scores.sort(reverse=True)
        results = []
        for score, idx in scores[:k]:
            doc = {**self.documents[idx], "score": score}
            results.append(doc)
        return results

    @staticmethod
    def _cosine_sim(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @property
    def count(self) -> int:
        return len(self.vectors)


# ══════════════════════════════════════════════════════════════════
# Store Registry — easy lookup by name
# ══════════════════════════════════════════════════════════════════

STORE_REGISTRY = {
    "faiss": FAISSStore,
    "chroma": ChromaStore,
    "pinecone": PineconeStore,
    "weaviate": WeaviateStore,
    "qdrant": QdrantStore,
    "milvus": MilvusStore,
    "pgvector": PgVectorStore,
    "memory": InMemoryStore,
}


def get_store(name: str, **kwargs) -> VectorStoreBase:
    """Get a vector store by name.

    Args:
        name: Store name (faiss, chroma, pinecone, weaviate, qdrant, milvus, pgvector, memory).
        **kwargs: Store-specific configuration.

    Returns:
        Initialized VectorStoreBase instance.
    """
    if name not in STORE_REGISTRY:
        available = ", ".join(STORE_REGISTRY.keys())
        raise ValueError(f"Unknown store: {name}. Available: {available}")

    return STORE_REGISTRY[name](**kwargs)
