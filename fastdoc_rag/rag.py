"""Hybrid RAG Pipeline — the complete end-to-end system.

Combines:
  - Unstructured's simplicity (flat vector search, easy setup)
  - RAG-Anything's accuracy (multimodal context at query time)
  - FastDoc-RAG's innovation (orig_elements = media survives chunking)

Flow:
  INGESTION (cheap — no LLM calls):
    Document → partition() → chunk_by_title() → embed → FAISS

  QUERY (smart — LLM only when needed):
    Query → embed → FAISS search → check orig_elements for media
    → text only? → GPT-4o-mini (cheap)
    → has images? → GPT-4o vision (accurate)
    → has tables? → include HTML in context

Usage:
    from fastdoc_rag.rag import RAGPipeline

    # One-line setup
    rag = RAGPipeline(openai_api_key="sk-...")

    # Ingest
    rag.ingest("paper.pdf")

    # Query
    answer = rag.query("What BLEU score did the Transformer achieve?")
"""

from __future__ import annotations

import base64
import logging
import os
from typing import Any, Callable, Dict, List, Optional

from fastdoc_rag.chunker import chunk_by_title
from fastdoc_rag.cleaners import clean_elements
from fastdoc_rag.elements import (
    CompositeElement,
    Element,
    ImageElement,
    Table,
)
from fastdoc_rag.parser import partition

logger = logging.getLogger("fastdoc_rag")


# ══════════════════════════════════════════════════════════════════
# Embedding Providers
# ══════════════════════════════════════════════════════════════════

class OpenAIEmbedder:
    """OpenAI text-embedding-3-small/large."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai required. Install: pip install openai")

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dims = 1536 if "small" in model else 3072

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts."""
        # OpenAI API limits: 8192 tokens per text, 2048 texts per batch
        all_embeddings = []
        batch_size = 100

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(input=batch, model=self.model)
            all_embeddings.extend([d.embedding for d in response.data])

        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        return self.embed([text])[0]


class HuggingFaceEmbedder:
    """Local HuggingFace sentence-transformers (free, no API key)."""

    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers required. Install: pip install sentence-transformers"
            )
        self.model = SentenceTransformer(model)
        self.dims = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed([text])[0]


# ══════════════════════════════════════════════════════════════════
# Vector Stores
# ══════════════════════════════════════════════════════════════════

class FAISSStore:
    """FAISS vector store with metadata."""

    def __init__(self, dims: int):
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss required. Install: pip install faiss-cpu")

        self.dims = dims
        self.index = faiss.IndexFlatIP(dims)  # inner product (cosine after normalization)
        self.documents: List[Dict[str, Any]] = []  # metadata store

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        """Add vectors + metadata to store."""
        import numpy as np
        import faiss

        vectors = np.array(embeddings, dtype="float32")
        # Normalize for cosine similarity
        faiss.normalize_L2(vectors)
        self.index.add(vectors)
        self.documents.extend(documents)

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """Search for top-k similar documents."""
        import numpy as np
        import faiss

        query = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents) and idx >= 0:
                doc = {**self.documents[idx]}
                doc["score"] = float(score)
                results.append(doc)

        return results

    @property
    def count(self) -> int:
        return self.index.ntotal


class ChromaStore:
    """ChromaDB persistent vector store."""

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

    def add(self, embeddings: List[List[float]], documents: List[Dict[str, Any]]):
        """Add vectors + metadata to store."""
        ids = [doc.get("id", f"doc_{i}") for i, doc in enumerate(documents)]
        texts = [doc.get("text", "") for doc in documents]
        metadatas = [{k: v for k, v in doc.items() if k not in ("text", "id") and isinstance(v, (str, int, float, bool))} for doc in documents]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def search(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """Search for top-k similar documents."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
        )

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
# LLM Providers
# ══════════════════════════════════════════════════════════════════

class OpenAILLM:
    """OpenAI GPT models — auto-routes between GPT-4o-mini and GPT-4o."""

    def __init__(self, api_key: str, text_model: str = "gpt-4o-mini", vision_model: str = "gpt-4o"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai required. Install: pip install openai")

        self.client = OpenAI(api_key=api_key)
        self.text_model = text_model
        self.vision_model = vision_model

    def generate(self, prompt: str, images: Optional[List[bytes]] = None) -> str:
        """Generate answer. Uses vision model if images provided."""
        if images:
            return self._generate_with_vision(prompt, images)
        return self._generate_text(prompt)

    def _generate_text(self, prompt: str) -> str:
        """Text-only generation with GPT-4o-mini."""
        response = self.client.chat.completions.create(
            model=self.text_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content

    def _generate_with_vision(self, prompt: str, images: List[bytes]) -> str:
        """Multimodal generation with GPT-4o (vision)."""
        content = [{"type": "text", "text": prompt}]

        for img_bytes in images:
            img_b64 = base64.b64encode(img_bytes).decode("utf-8")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            })

        response = self.client.chat.completions.create(
            model=self.vision_model,
            messages=[{"role": "user", "content": content}],
            temperature=0,
        )
        return response.choices[0].message.content


# ══════════════════════════════════════════════════════════════════
# RAG Pipeline (End-to-End)
# ══════════════════════════════════════════════════════════════════

class RAGPipeline:
    """Complete RAG pipeline — ingest documents + query with LLM.

    Usage:
        rag = RAGPipeline(openai_api_key="sk-...")
        rag.ingest("paper.pdf")
        answer = rag.query("What is the main contribution?")
    """

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        embedding_model: str = "text-embedding-3-small",
        text_model: str = "gpt-4o-mini",
        vision_model: str = "gpt-4o",
        vector_store: str = "faiss",
        store_kwargs: Optional[Dict[str, Any]] = None,
        chunk_size: int = 3000,
        max_tokens: Optional[int] = None,
        strategy: str = "fast",
    ):
        """Initialize RAG pipeline.

        Args:
            openai_api_key: OpenAI API key (or set OPENAI_API_KEY env var).
            embedding_model: Embedding model name.
            text_model: LLM for text-only queries.
            vision_model: LLM for queries with images.
            vector_store: "faiss" or "chroma".
            chroma_persist_dir: Directory for Chroma persistence.
            chunk_size: Max characters per chunk.
            max_tokens: Max tokens per chunk (overrides chunk_size).
            strategy: PDF parsing strategy ("fast", "hi_res", "auto").
        """
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key required. Pass openai_api_key or set OPENAI_API_KEY.")

        # Initialize components
        self.embedder = OpenAIEmbedder(api_key=api_key, model=embedding_model)
        self.llm = OpenAILLM(api_key=api_key, text_model=text_model, vision_model=vision_model)

        # Initialize vector store (supports 8 providers)
        from fastdoc_rag.vectorstores import get_store, STORE_REGISTRY
        kwargs = store_kwargs or {}
        if vector_store == "faiss" and "dims" not in kwargs:
            kwargs["dims"] = self.embedder.dims
        elif vector_store == "chroma" and "collection_name" not in kwargs:
            kwargs["collection_name"] = "fastdoc"
        self.store = get_store(vector_store, **kwargs)

        self.chunk_size = chunk_size
        self.max_tokens = max_tokens
        self.strategy = strategy

        # Track ingested chunks (for orig_elements access)
        self._chunks: List[Element] = []
        self._chunk_map: Dict[str, Element] = {}  # id → chunk

        logger.info(
            "RAGPipeline initialized: embed=%s, llm=%s/%s, store=%s",
            embedding_model, text_model, vision_model, vector_store,
        )

    def ingest(
        self,
        file_path: str,
        clean_text: bool = True,
        strategy: Optional[str] = None,
    ) -> int:
        """Ingest a document into the RAG pipeline.

        Parses → cleans → chunks → embeds → stores.
        No LLM calls. Cheap.

        Args:
            file_path: Path to document (PDF, DOCX, HTML, etc.)
            clean_text: Apply text cleaning (ligatures, whitespace, quotes).
            strategy: Override default strategy for this file.

        Returns:
            Number of chunks stored.
        """
        logger.info("Ingesting: %s", file_path)

        # Step 1: Parse
        elements = partition(file_path, strategy=strategy or self.strategy)
        logger.info("Parsed %d elements", len(elements))

        # Step 2: Clean
        if clean_text:
            elements = clean_elements(elements)

        # Step 3: Chunk (with orig_elements!)
        chunks = chunk_by_title(
            elements,
            chunk_size=self.chunk_size,
            max_tokens=self.max_tokens,
            include_orig_elements=True,
        )
        logger.info("Created %d chunks", len(chunks))

        # Step 4: Prepare documents for embedding
        texts = []
        documents = []

        for i, chunk in enumerate(chunks):
            text = str(chunk).strip()
            if not text or len(text) < 10:
                continue

            chunk_id = f"{os.path.basename(file_path)}_{i}"

            # Metadata (lightweight — no images/tables in metadata!)
            doc = {
                "id": chunk_id,
                "text": text,
                "chunk_index": i,
                "page": chunk.metadata.page if hasattr(chunk.metadata, 'page') else 0,
                "element_type": type(chunk).__name__,
                "filename": os.path.basename(file_path),
            }

            texts.append(text)
            documents.append(doc)

            # Track chunk for orig_elements access at query time
            self._chunks.append(chunk)
            self._chunk_map[chunk_id] = chunk

        # Step 5: Embed
        logger.info("Embedding %d chunks...", len(texts))
        embeddings = self.embedder.embed(texts)

        # Step 6: Store
        self.store.add(embeddings, documents)
        logger.info("Stored %d chunks in vector store (total: %d)", len(texts), self.store.count)

        return len(texts)

    def query(
        self,
        question: str,
        k: int = 5,
        include_media: bool = True,
    ) -> str:
        """Query the RAG pipeline.

        Retrieves relevant chunks, detects media (tables/images) via
        orig_elements, and routes to the right LLM:
        - Text only → GPT-4o-mini (cheap)
        - Has images → GPT-4o vision (accurate)

        Args:
            question: User's question.
            k: Number of chunks to retrieve.
            include_media: Include tables/images from orig_elements.

        Returns:
            LLM-generated answer string.
        """
        logger.info("Query: %s", question[:80])

        # Step 1: Embed query
        query_embedding = self.embedder.embed_query(question)

        # Step 2: Search vector store
        results = self.store.search(query_embedding, k=k)

        if not results:
            return "No relevant documents found."

        # Step 3: Build context + detect media
        context_parts = []
        tables_html = []
        images_bytes = []

        for result in results:
            chunk_id = result.get("id", "")
            text = result.get("text", "")
            score = result.get("score", 0)
            page = result.get("page", "?")

            context_parts.append(f"[Page {page}, relevance {score:.2f}]\n{text}")

            # Check orig_elements for media
            if include_media and chunk_id in self._chunk_map:
                chunk = self._chunk_map[chunk_id]

                if hasattr(chunk, "get_tables"):
                    for table in chunk.get_tables():
                        tables_html.append(table.to_html())

                if hasattr(chunk, "get_images"):
                    for img in chunk.get_images():
                        images_bytes.append(img.image_bytes)

                # Also check if chunk IS a table/image
                if isinstance(chunk, Table):
                    tables_html.append(chunk.to_html())
                elif isinstance(chunk, ImageElement):
                    images_bytes.append(chunk.image_bytes)

        context = "\n\n---\n\n".join(context_parts)

        # Add tables to context as text
        if tables_html:
            context += "\n\n--- TABLES ---\n\n"
            for i, html in enumerate(tables_html):
                context += f"Table {i + 1}:\n{html}\n\n"

        # Step 4: Build prompt
        prompt = f"""You are a helpful assistant answering questions based on document context.
Use the context below to answer the question. Synthesize information from all provided chunks.
If tables are provided, use the data from them.
If images are provided, describe what you see.
Always try to answer based on whatever relevant information is available in the context.
Only say you cannot answer if the context is completely unrelated to the question.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

        # Step 5: Route to right LLM
        if images_bytes:
            logger.info("Query has %d images → using vision model", len(images_bytes))
            answer = self.llm.generate(prompt, images=images_bytes)
        else:
            logger.info("Query is text-only → using text model")
            answer = self.llm.generate(prompt)

        return answer

    def search(self, question: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search without LLM generation. Returns raw results with media info.

        Useful for debugging or custom answer generation.
        """
        query_embedding = self.embedder.embed_query(question)
        results = self.store.search(query_embedding, k=k)

        # Enrich results with media info
        for result in results:
            chunk_id = result.get("id", "")
            result["has_tables"] = False
            result["has_images"] = False

            if chunk_id in self._chunk_map:
                chunk = self._chunk_map[chunk_id]
                if hasattr(chunk, "get_tables"):
                    result["has_tables"] = len(chunk.get_tables()) > 0
                if hasattr(chunk, "get_images"):
                    result["has_images"] = len(chunk.get_images()) > 0
                if isinstance(chunk, Table):
                    result["has_tables"] = True
                if isinstance(chunk, ImageElement):
                    result["has_images"] = True

        return results

    def ingest_directory(
        self,
        dir_path: str,
        extensions: Optional[List[str]] = None,
        recursive: bool = True,
    ) -> int:
        """Ingest all documents in a directory.

        Args:
            dir_path: Path to directory.
            extensions: File extensions to include (e.g., [".pdf", ".docx"]).
                       None = all supported formats.
            recursive: Search subdirectories.

        Returns:
            Total number of chunks stored.
        """
        from fastdoc_rag.file_detect import _EXT_MAP

        if extensions is None:
            extensions = list(_EXT_MAP.keys())

        total = 0
        for root, dirs, files in os.walk(dir_path):
            for fname in files:
                ext = os.path.splitext(fname)[1].lower()
                if ext in extensions:
                    fpath = os.path.join(root, fname)
                    try:
                        count = self.ingest(fpath)
                        total += count
                        logger.info("Ingested %s: %d chunks", fname, count)
                    except Exception as e:
                        logger.warning("Failed to ingest %s: %s", fname, e)

            if not recursive:
                break

        logger.info("Directory ingestion complete: %d total chunks from %s", total, dir_path)
        return total
