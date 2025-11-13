import os
import re
import hashlib
import logging
from typing import Iterable, Dict, List, Optional

import httpx

# Embeddings
from sentence_transformers import SentenceTransformer

# Chroma
import chromadb
from chromadb.utils import embedding_functions

LOG = logging.getLogger("rag")

# ---------------- Environment / Config ----------------
def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)

# Chroma path (persistent)
CHROMA_DIR = _env("CHROMA_DIR", "./.chroma")

# Ollama
OLLAMA_BASE = _env("OLLAMA_BASE", "http://localhost:11434")
OLLAMA_MODEL = _env("OLLAMA_MODEL", "llama3.1:8b")

# Embedding model
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

SYSTEM_PROMPT = (
    "You are a helpful wiki assistant. Use ONLY the provided context. "
    "If the answer is not present, say you don't know. "
    "Return a concise answer followed by a 'Sources:' list of the provided source labels."
)

# ---------------- Embeddings (lazy) ----------------
_embedder: Optional[SentenceTransformer] = None
def embedder():
    global _embedder
    if _embedder is None:
        LOG.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder

# ---------------- Chunking ----------------
def chunk_markdown(text: str, max_chars=1800, overlap=200) -> Iterable[str]:
    """
    Chunk markdown or code text by blank lines and headers with some overlap.
    """
    if not text:
        return []
    parts = re.split(r"\n(?=#)|\n{2,}", text)
    buf = ""
    for part in parts:
        part = (part or "").strip()
        if not part:
            continue
        if len(buf) + len(part) + 1 <= max_chars:
            buf += ("\n" if buf else "") + part
        else:
            if buf:
                yield buf.strip()
            tail = buf[-overlap:] if overlap and len(buf) > overlap else ""
            buf = (tail + "\n" + part).strip()
    if buf.strip():
        yield buf.strip()

def mk_id(kind: str, identity: str, chunk: str) -> str:
    h = hashlib.sha1((kind + identity + chunk).encode()).hexdigest()[:16]
    return f"{kind}:{identity}:{h}"

# ---------------- VectorStore (Chroma) ----------------
class VectorStore:
    """Chroma wrapper with per-project collections and configurable embedder."""
    def __init__(self, path: str = CHROMA_DIR):
        LOG.info("Initializing Chroma PersistentClient at %s", path)
        self.client = chromadb.PersistentClient(path=path)
        self.embedder_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )

    def get_or_create_collection(self, project_id: str):
        name = f"proj_{project_id}"
        return self.client.get_or_create_collection(name=name, embedding_function=self.embedder_fn)

    def upsert_project(self, project_id: str, docs: List[Dict]):
        if not docs:
            return
        col = self.get_or_create_collection(project_id)
        ids   = [d["id"] for d in docs]
        texts = [d["text"] for d in docs]
        metas = [d["meta"] for d in docs]
        col.upsert(ids=ids, documents=texts, metadatas=metas)

    def search_project(self, project_id: str, query: str, k: int = 6) -> List[Dict]:
        col = self.get_or_create_collection(project_id)
        res = col.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
        outs = []
        if res.get("documents"):
            for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                outs.append({"text": t, "meta": m, "score": float(d)})
        return outs

    def search_multi(self, project_ids: List[str], query: str, k: int = 6) -> List[Dict]:
        # simple merge: query each project and merge by score (ascending distance)
        all_hits = []
        for pid in project_ids:
            hits = self.search_project(pid, query, k)
            for h in hits:
                # add project provenance
                h["meta"]["project_id"] = pid
            all_hits.extend(hits)
        all_hits.sort(key=lambda x: x.get("score", 1.0))
        return all_hits[:k]

# ---------------- Builders (docs/runbooks/code) ----------------
def build_docs(docs_items: List[Dict]) -> List[Dict]:
    out = []
    for item in docs_items:
        path = item.get("path", "unknown.md")
        text = item.get("text", "") or ""
        for ch in chunk_markdown(text):
            out.append({
                "id": mk_id("file", path, ch),
                "text": ch,
                "meta": {"source": path, "kind": "file"},
            })
    return out

def build_runbooks(rb_items: List[Dict]) -> List[Dict]:
    out = []
    for rb in rb_items:
        identity = f"runbook:{rb.get('id')}:{rb.get('title')}"
        base_meta = {
            "source": f"DB:runbook#{rb.get('id')}:{rb.get('title')}",
            "kind": "runbook",
            "service": rb.get("service"),
            "severity": rb.get("severity"),
            "title": rb.get("title"),
        }
        text = (rb.get("markdown") or "").strip()
        if not text:
            continue
        for ch in chunk_markdown(text):
            out.append({
                "id": mk_id("runbook", identity, ch),
                "text": ch,
                "meta": base_meta,
            })
    return out

def build_source(source_items: List[Dict]) -> List[Dict]:
    out = []
    for item in source_items:
        path = item.get("path", "unknown.java")
        text = item.get("text", "") or ""
        for ch in chunk_markdown(text, max_chars=1400, overlap=120):
            out.append({
                "id": mk_id("code", path, ch),
                "text": ch,
                "meta": {"source": path, "kind": "code", "language": "java"},
            })
    return out

# ---------------- Ollama synthesis ----------------
async def _ollama_generate_async(prompt: str, timeout: int = 180) -> str:
    """
    Calls Ollama asynchronously using httpx.AsyncClient.
    """
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        )
        r.raise_for_status()
        return (r.json() or {}).get("response", "").strip()

def _format_context(contexts: List[Dict]) -> str:
    blocks = []
    for c in contexts:
        src = c["meta"].get("source", "")
        txt = c["text"].strip()
        if len(txt) > 1200:
            txt = txt[:1200] + "\n...[truncated]"
        blocks.append(f"[{src}]\n{txt}")
    return "\n\n".join(blocks)

# async def synthesize(question: str, contexts: List[Dict]) -> Dict:
#     """
#     Generate an answer using Ollama, grounded in the provided contexts.
#     Returns a structured dict:
#       {
#         "answer": "...",
#         "used_sources": ["src/path1", "DB:runbook#..."]
#       }
#     """
#     if not contexts:
#         return {
#             "answer": "I don’t have enough information in the repository to answer that.",
#             "used_sources": []
#         }
#
#     # --- Build formatted context ---
#     blocks = []
#     for c in contexts:
#         src = c["meta"].get("source", "")
#         txt = c["text"]
#         if len(txt) > 1200:
#             txt = txt[:1200] + "\n...[truncated]"
#         blocks.append(f"[{src}]\n{txt}")
#     context_block = "\n\n".join(blocks)
#
#     # --- Compose the prompt text (this replaces the missing user_prompt) ---
#     user_prompt = (
#         f"Question:\n{question}\n\n"
#         f"Context (citations in square brackets):\n{context_block}\n\n"
#         "Instructions:\n"
#         "- Answer using only the context above.\n"
#         "- If unknown, say you don't know.\n"
#         "- End with a 'Sources:' list of the square-bracket labels you used."
#     )
#     prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"
#
#     # --- Call Ollama async ---
#     try:
#         async with httpx.AsyncClient(timeout=180.0) as client:
#             r = await client.post(
#                 f"{OLLAMA_BASE}/api/generate",
#                 json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
#             )
#             r.raise_for_status()
#             text = (r.json() or {}).get("response", "").strip()
#     except Exception as e:
#         # Fallback extractive answer
#         used = []
#         parts = [f"Q: {question}", "", "Answer (fallback):"]
#         for c in contexts:
#             src = c["meta"].get("source", "")
#             if src not in used:
#                 used.append(src)
#             snippet = c["text"][:600] + ("…" if len(c["text"]) > 600 else "")
#             parts.append(f"- From {src}: {snippet}")
#         parts += ["", "Sources:"] + [f"- {s}" for s in used]
#         parts.append(f"\n[Note: Ollama call failed: {e}]")
#         return {"answer": "\n".join(parts), "used_sources": used}
#
#     # --- Extract cited sources if the LLM appended a "Sources:" block ---
#     used_sources = []
#     m = re.search(r"Sources:\s*(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
#     if m:
#         block = m.group(1)
#         labels = [line.strip().lstrip("- ").strip() for line in block.splitlines() if line.strip()]
#         used_sources = labels
#
#     return {"answer": text, "used_sources": used_sources}


async def synthesize(question: str, contexts: List[Dict]) -> str:
    """
    Use Ollama to synthesize an answer grounded in retrieved context.
    Falls back to an extractive summary if Ollama is unavailable.
    """
    if not contexts:
        return "I don’t have enough information in the repository to answer that."

    context_block = _format_context(contexts)
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Context (citations in square brackets):\n{context_block}\n\n"
        "Instructions:\n"
        "- Answer using only the context above.\n"
        "- If unknown, say you don't know.\n"
        "- End with a 'Sources:' list of the square-bracket labels you used."
    )
    prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"

    try:
        return await _ollama_generate_async(prompt)
    except Exception as e:
        LOG.warning("Ollama call failed: %s. Falling back to extractive answer.", e)
        # Fallback: extractive summary
        used = set()
        parts = [f"Q: {question}", "", "Answer (fallback):"]
        for c in contexts:
            src = c["meta"].get("source", "")
            if src not in used:
                parts.append(f"- From {src}:")
                used.add(src)
            snippet = c["text"][:600] + ("…" if len(c["text"]) > 600 else "")
            parts.append(f"  {snippet}")
        if contexts:
            parts += ["", "Sources:"] + [f"- {c['meta'].get('source','')}" for c in contexts]
        parts.append(f"\n[Note: Ollama call failed: {e}]")
        return "\n".join(parts)


# import os, re, hashlib
# from typing import Iterable, Dict, List
#
# import httpx
# _httpx_client = httpx.AsyncClient(timeout=120.0)
# from sentence_transformers import SentenceTransformer
# # model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
# # texts = [d["text"] for d in docs]  # list of chunks
# # embs = model.encode(texts, batch_size=64, convert_to_numpy=True)
# import chromadb
# from chromadb.utils import embedding_functions
#
# # ---------------- Environment ----------------
# def _env(name: str, default: str = "") -> str:
#     return os.getenv(name, default)
#
# OLLAMA_MODEL = _env("OLLAMA_MODEL", "llama3.1:8b")
# OLLAMA_BASE  = _env("OLLAMA_BASE", "http://localhost:11434")
#
# SYSTEM_PROMPT = (
#     "You are a helpful wiki assistant. Use ONLY the provided context. "
#     "If the answer is not present, say you don't know. "
#     "Return a concise answer followed by a 'Sources:' list of the provided source labels."
# )
#
# # ---------------- Embeddings & Chunking ----------------
# _model = None
# def embedder():
#     """Lazy-load the embedding model."""
#     global _model
#     if _model is None:
#         _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#     return _model
#
# def chunk_markdown(text: str, max_chars=1800, overlap=200) -> Iterable[str]:
#     """
#     Chunk markdown or code text by blank lines and headers with some overlap.
#     """
#     parts = re.split(r"\n(?=#)|\n{2,}", text)
#     buf = ""
#     for part in parts:
#         part = (part or "").strip()
#         if not part:
#             continue
#         if len(buf) + len(part) + 1 <= max_chars:
#             buf += ("\n" if buf else "") + part
#         else:
#             if buf:
#                 yield buf.strip()
#             tail = buf[-overlap:] if overlap and len(buf) > overlap else ""
#             buf = (tail + "\n" + part).strip()
#     if buf.strip():
#         yield buf.strip()
#
# def mk_id(kind: str, identity: str, chunk: str) -> str:
#     h = hashlib.sha1((kind + identity + chunk).encode()).hexdigest()[:16]
#     return f"{kind}:{identity}:{h}"
#
# class VectorStore:
#     """Wrapper for Chroma vector DB with embeddings; supports per-project collections."""
#     def __init__(self, path="./.chroma"):
#         # single persistent client
#         self.client = chromadb.PersistentClient(path=path)
#         # default embedder using sentence-transformers (same as before)
#         self.embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
#             model_name="sentence-transformers/all-MiniLM-L6-v2"
#         )
#
#     def get_or_create_collection(self, project_id: str):
#         name = f"proj_{project_id}"
#         return self.client.get_or_create_collection(name=name, embedding_function=self.embedder)
#
#     def upsert_project(self, project_id: str, docs: list[dict]):
#         if not docs:
#             return
#         col = self.get_or_create_collection(project_id)
#         ids = [d["id"] for d in docs]
#         texts = [d["text"] for d in docs]
#         metas = [d["meta"] for d in docs]
#         col.upsert(ids=ids, documents=texts, metadatas=metas)
#
#     def search_project(self, project_id: str, query: str, k=6):
#         col = self.get_or_create_collection(project_id)
#         res = col.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
#         outs = []
#         if res.get("documents"):
#             for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
#                 outs.append({"text": t, "meta": m, "score": float(d)})
#         return outs
#
#     def search_multi(self, project_ids: list[str], query: str, k=6):
#         """
#         Search multiple project collections by querying each and merging results (simple merge by score).
#         """
#         all_hits = []
#         for pid in project_ids:
#             hits = self.search_project(pid, query, k)
#             for h in hits:
#                 h["meta"]["project_id"] = pid
#             all_hits.extend(hits)
#         # sort by score ascending (Chroma distance) -> lower means closer; convert to descending relevance
#         all_hits.sort(key=lambda x: x.get("score", 1.0))
#         return all_hits[:k]

# ---------------- Vector Store ----------------
# class VectorStore:
#     """Wrapper for Chroma vector DB with embeddings."""
#     def __init__(self, path="./.chroma", collection="java-wiki"):
#         self.client = chromadb.PersistentClient(path=path)
#         self.collection = self.client.get_or_create_collection(
#             name=collection,
#             embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
#                 model_name="sentence-transformers/all-MiniLM-L6-v2"
#             ),
#         )
#
#     def upsert(self, docs: List[Dict]):
#         if not docs:
#             return
#         ids   = [d["id"] for d in docs]
#         texts = [d["text"] for d in docs]
#         metas = [d["meta"] for d in docs]
#         self.collection.upsert(ids=ids, documents=texts, metadatas=metas)
#
#     def search(self, query: str, k=6) -> List[Dict]:
#         res = self.collection.query(
#             query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"]
#         )
#         outs = []
#         if res.get("documents"):
#             for t, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
#                 outs.append({"text": t, "meta": m, "score": float(d)})
#         return outs
#
# # ---------------- Builders ----------------
# def build_docs(docs_items: List[Dict]) -> List[Dict]:
#     out = []
#     for item in docs_items:
#         path = item.get("path", "unknown.md")
#         text = item.get("text", "")
#         for ch in chunk_markdown(text):
#             out.append({
#                 "id": mk_id("file", path, ch),
#                 "text": ch,
#                 "meta": {"source": path, "kind": "file"},
#             })
#     return out
#
# def build_runbooks(rb_items: List[Dict]) -> List[Dict]:
#     out = []
#     for rb in rb_items:
#         identity = f"runbook:{rb.get('id')}:{rb.get('title')}"
#         base_meta = {
#             "source": f"DB:runbook#{rb.get('id')}:{rb.get('title')}",
#             "kind": "runbook",
#             "service": rb.get("service"),
#             "severity": rb.get("severity"),
#             "title": rb.get("title"),
#         }
#         text = (rb.get("markdown") or "").strip()
#         if not text:
#             continue
#         for ch in chunk_markdown(text):
#             out.append({
#                 "id": mk_id("runbook", identity, ch),
#                 "text": ch,
#                 "meta": base_meta,
#             })
#     return out
#
# def build_source(source_items: List[Dict]) -> List[Dict]:
#     """
#     Convert exported Java source files into retrievable chunks.
#     """
#     out = []
#     for item in source_items:
#         path = item.get("path", "unknown.java")
#         text = item.get("text", "")
#         # chunk smaller for code readability
#         for ch in chunk_markdown(text, max_chars=1400, overlap=120):
#             out.append({
#                 "id": mk_id("code", path, ch),
#                 "text": ch,
#                 "meta": {"source": path, "kind": "code", "language": "java"},
#             })
#     return out

# ---------------- Ollama Synthesis ----------------
# def _format_context(contexts: List[Dict]) -> str:
#     blocks = []
#     for c in contexts:
#         src = c["meta"].get("source", "")
#         txt = c["text"].strip()
#         blocks.append(f"[{src}]\n{txt}")
#     return "\n\n".join(blocks)

# def _ollama_generate(prompt: str, timeout: int = 180) -> str:
#     resp = requests.post(
#         f"{OLLAMA_BASE}/api/generate",
#         json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
#         timeout=timeout,
#     )
#     resp.raise_for_status()
#     return (resp.json() or {}).get("response", "").strip()
#
# def synthesize(question: str, contexts: List[Dict]) -> str:
#     """
#     Use Ollama to synthesize an answer grounded in retrieved context.
#     """
#     if not contexts:
#         return "I don’t have enough information in the repository to answer that."
#
#     context_block = _format_context(contexts)
#     user_prompt = (
#         f"Question:\n{question}\n\n"
#         f"Context (citations in square brackets):\n{context_block}\n\n"
#         "Instructions:\n"
#         "- Answer using only the context above.\n"
#         "- If unknown, say you don't know.\n"
#         "- End with a 'Sources:' list of the square-bracket labels you used."
#     )
#     prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"
#
#     try:
#         return _ollama_generate(prompt)
#     except requests.RequestException as e:
#         return f"Ollama request failed: {e}"

def _format_context(contexts):
    blocks=[]
    for c in contexts:
        txt = c["text"]
        if len(txt) > 1200:
            txt = txt[:1200] + "\n...[truncated]"
        blocks.append(f"[{c['meta'].get('source','')}]\\n{txt}")
    return "\\n\\n".join(blocks)

async def _ollama_generate_async(prompt: str, timeout: int = 180) -> str:
    """
    Calls Ollama asynchronously using httpx.AsyncClient.
    """
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(
            f"{OLLAMA_BASE}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        )
        r.raise_for_status()
        return (r.json() or {}).get("response", "").strip()

async def synthesize(question: str, contexts: List[Dict]) -> str:
    """
    Generate an answer using Ollama, grounded in the provided contexts.
    Falls back to an extractive summary if Ollama call fails.
    """
    if not contexts:
        return "I don’t have enough information in the repository to answer that."

    context_block = _format_context(contexts)
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Context (citations in square brackets):\n{context_block}\n\n"
        "Instructions:\n"
        "- Answer using only the context above.\n"
        "- If unknown, say you don't know.\n"
        "- End with a 'Sources:' list of the square-bracket labels you used."
    )
    prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"

    try:
        return await _ollama_generate_async(prompt)
    except Exception as e:
        # Fallback extractive answer
        used = set()
        parts = [f"Q: {question}", "", "Answer (fallback):"]
        for c in contexts:
            src = c["meta"].get("source", "")
            if src not in used:
                parts.append(f"- From {src}:")
                used.add(src)
            snippet = c["text"][:600] + ("…" if len(c["text"]) > 600 else "")
            parts.append(f"  {snippet}")
        if contexts:
            parts += ["", "Sources:"] + [f"- {c['meta'].get('source','')}" for c in contexts]
        parts.append(f"\n[Note: Ollama call failed: {e}]")
        return "\n".join(parts)

