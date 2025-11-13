import os
import logging
import asyncio
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from repo_manager import clone_or_update_repo, changed_files_since, repo_path, list_files_in_repo
from rag import VectorStore, build_docs, build_runbooks, build_source, synthesize
from self_evolve_doc import suggest_and_maybe_pr, changed_files_since

LOG = logging.getLogger("uvicorn.error")

# ENV defaults
REPOS_ROOT = os.getenv("REPOS_ROOT", "/data/repos")
DEFAULT_BRANCH = os.getenv("DEFAULT_BRANCH", "main")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", None)
SSH_KEY_PATH = os.getenv("SSH_KEY_PATH")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./.chroma")

# FastAPI app
app = FastAPI(title="RAG Multi-Project Indexer")

# Vector store (Chroma wrapper from rag.py)
store = VectorStore(path=CHROMA_DIR)

# In-memory project registry: project_id -> {repo_url, branch, last_indexed_commit}
PROJECT_REGISTRY: Dict[str, Dict[str, Any]] = {}

# ==== Pydantic models ====
class ProjectRegister(BaseModel):
    name: str
    repo_url: str
    branch: Optional[str] = None
    token: Optional[str] = None

class AskBody(BaseModel):
    q: str
    k: int = 6
    projects: Optional[List[str]] = None

# ==== Helpers ====
def _detect_files_for_initial_index(project_id: str) -> List[str]:
    """
    Heuristic scan: pick .java and markdown-like files for initial indexing.
    """
    files = list_files_in_repo(project_id)
    picks = []
    for f in files:
        if f.endswith((".java", ".md", ".markdown", ".rst", ".adoc")):
            picks.append(f)
    # fallback: index all text files if none found
    if not picks:
        for f in files:
            if not f.endswith((".class", ".jar", ".png", ".jpg", ".exe", ".zip")):
                picks.append(f)
    return picks

def _read_file_text(repo_root, rel_path: str) -> str:
    p = repo_root / rel_path
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        LOG.warning("Failed to read %s: %s", p, e)
        return ""

# ==== Endpoints ====

@app.post("/projects")
async def register_project(p: ProjectRegister):
    """
    Register a repo by name and repo_url (and optional branch/token).
    This clones/pulls the repo and performs an initial index of detected files.
    """
    project_id = p.name.strip()
    if not project_id:
        raise HTTPException(status_code=400, detail="project name is required")

    if project_id in PROJECT_REGISTRY:
        raise HTTPException(status_code=409, detail=f"project '{project_id}' already registered")

    branch = p.branch or DEFAULT_BRANCH
    token = p.token if p.token else (GITHUB_TOKEN if GITHUB_TOKEN else None)

    repo_url = (p.repo_url or "").strip()
    if not repo_url:
        raise HTTPException(status_code=400, detail="repo_url is required")

    # Normalize: allow https browser urls (append .git) and accept ssh urls as-is
    if repo_url.startswith("http") and not repo_url.endswith(".git"):
        repo_url = repo_url.rstrip("/") + ".git"

    LOG.info("Register request: %s -> %s (branch=%s)", project_id, repo_url, branch)

    # clone/pull in thread to avoid blocking event loop
    try:
        repo, head = await run_in_threadpool(clone_or_update_repo, project_id, repo_url, branch, SSH_KEY_PATH, token)
    except Exception as e:
        LOG.exception("clone_or_update_repo failed")
        raise HTTPException(status_code=500, detail=f"clone_failed: {e}")

    repo_root = repo_path(project_id)

    # Heuristic pick files to index
    file_list = await run_in_threadpool(_detect_files_for_initial_index, project_id)

    docs_items = []
    rb_items = []   # repo-level runbooks (if any)
    src_items = []

    for rel in file_list:
        full_text = _read_file_text(repo_root, rel)
        if rel.endswith(".java"):
            src_items.append({"path": rel, "text": full_text})
        else:
            # treat as doc / markdown
            docs_items.append({"path": rel, "text": full_text})

    # Build chunks
    to_upsert = []
    to_upsert += build_docs(docs_items)
    to_upsert += build_runbooks(rb_items)
    to_upsert += build_source(src_items)

    try:
        # upsert into per-project collection
        await run_in_threadpool(store.upsert_project, project_id, to_upsert)
    except Exception as e:
        LOG.exception("Chroma upsert failed")
        raise HTTPException(status_code=500, detail=f"index_failed: {e}")

    # persist registration in-memory (consider storing to DB or file for durability)
    PROJECT_REGISTRY[project_id] = {
        "repo_url": repo_url,
        "branch": branch,
        "last_indexed_commit": head,
        "token": token
    }
    return {"project_id": project_id, "commit": head, "indexed_chunks": len(to_upsert)}

@app.get("/projects/{project_id}/reindex")
async def reindex_project(project_id: str):
    """
    Incrementally reindex changed files since last indexed commit for this project.
    """
    meta = PROJECT_REGISTRY.get(project_id)
    if not meta:
        raise HTTPException(status_code=404, detail="project_not_registered")
    repo_url = meta["repo_url"]
    branch = meta.get("branch", DEFAULT_BRANCH)
    token = GITHUB_TOKEN

    try:
        repo, head = await run_in_threadpool(clone_or_update_repo, project_id, repo_url, branch, SSH_KEY_PATH, token)
    except Exception as e:
        LOG.exception("clone_or_update_repo failed (reindex)")
        raise HTTPException(status_code=500, detail=str(e))

    last_sha = meta.get("last_indexed_commit")
    try:
        changed, new_head = await run_in_threadpool(changed_files_since, project_id, last_sha)
    except Exception as e:
        LOG.exception("changed_files_since failed")
        # fallback: treat as full reindex
        changed = _detect_files_for_initial_index(project_id)
        new_head = head

    LOG.info("Reindex for %s: %d changed files", project_id, len(changed))

    repo_root = repo_path(project_id)
    docs_items = []
    rb_items = []
    src_items = []

    for fp in changed:
        if fp.endswith((".class", ".jar", ".png", ".jpg", ".exe")):
            continue
        full = repo_root / fp
        if not full.exists():
            continue
        txt = _read_file_text(repo_root, fp)
        if fp.endswith(".java"):
            src_items.append({"path": fp, "text": txt})
        else:
            docs_items.append({"path": fp, "text": txt})

    to_upsert = []
    to_upsert += build_docs(docs_items)
    to_upsert += build_runbooks(rb_items)
    to_upsert += build_source(src_items)

    try:
        await run_in_threadpool(store.upsert_project, project_id, to_upsert)
    except Exception as e:
        LOG.exception("Chroma upsert failed (reindex)")
        raise HTTPException(status_code=500, detail=str(e))

    meta["last_indexed_commit"] = new_head
    return {"project_id": project_id, "new_commit": new_head, "indexed": len(to_upsert)}

@app.post("/projects/webhook")
async def projects_webhook(req: Request):
    """
    Accept GitHub push webhook (or forwarded webhook). Attempts to match a registered project
    by repo url or full_name; if not found, tries auto-registering using repository.html_url.
    If matched, trigger background reindex and return queued status.
    """
    try:
        payload = await req.json()
    except Exception:
        raise HTTPException(status_code=400, detail="invalid_json")

    repo = payload.get("repository", {}) or {}
    full_name = repo.get("full_name")
    html_url = repo.get("html_url") or repo.get("url")
    ref = payload.get("ref")

    matched = None
    for pid, meta in PROJECT_REGISTRY.items():
        if meta.get("repo_url"):
            ru = meta["repo_url"]
            if full_name and full_name in ru:
                matched = pid
                break
            if html_url and html_url in ru:
                matched = pid
                break
            if ru.endswith(f"/{full_name}.git") if full_name else False:
                matched = pid
                break
        if pid == full_name:
            matched = pid
            break

    if not matched:
        # Try to auto-register using full_name and html_url -> convert to .git url
        if full_name and html_url:
            repo_url = html_url
            if repo_url.endswith("/"):
                repo_url = repo_url[:-1]
            if repo_url.startswith("http") and not repo_url.endswith(".git"):
                repo_url = repo_url + ".git"
            LOG.info("Auto-register from webhook: %s -> %s", full_name, repo_url)
            reg = ProjectRegister(name=full_name, repo_url=repo_url)
            try:
                return await register_project(reg)
            except HTTPException as e:
                raise
            except Exception as e:
                LOG.exception("Auto-register failed")
                raise HTTPException(status_code=500, detail=str(e))
        raise HTTPException(status_code=404, detail="no_registered_project_found")

    # schedule background reindex
    asyncio.create_task(background_reindex(matched))
    return {"status": "reindex_queued", "project_id": matched, "ref": ref}

async def background_reindex(project_id: str):
    try:
        LOG.info("Starting background reindex for %s", project_id)
        await reindex_project(project_id)
        LOG.info("Background reindex finished for %s", project_id)
    except Exception:
        LOG.exception("Background reindex failed for %s", project_id)

@app.post("/ask")
async def ask(b: AskBody):
    """
    Ask a question across specified projects or across all registered projects.
    """
    if b.projects:
        pids = b.projects
    else:
        pids = list(PROJECT_REGISTRY.keys())
    if not pids:
        raise HTTPException(status_code=400, detail="no_projects_registered")
    # Run search in threadpool (Chroma client is not fully async)
    hits = await run_in_threadpool(store.search_multi, pids, b.q, b.k)
    # Synthesize with LLM (async)
    answer = await synthesize(b.q, hits)
    return {"answer": answer, "contexts": hits}

# @app.post("/ask")
# async def ask(b: AskBody):
#     if b.projects:
#         pids = b.projects
#     else:
#         pids = list(PROJECT_REGISTRY.keys())
#     if not pids:
#         raise HTTPException(status_code=400, detail="no_projects_registered")
#
#     hits = await run_in_threadpool(store.search_multi, pids, b.q, b.k)
#     result = await synthesize(b.q, hits)
#
#     # Ensure answer is a plain string (guard against model returning None or numbers)
#     answer_str = str(result.get("answer", ""))
#
#     # Build safe JSON response
#     body = {
#         "answer": answer_str,
#         "used_sources": result.get("used_sources", []),
#         "contexts": hits
#     }
#
#     return JSONResponse(content=body)

@app.get("/projects")
def list_projects():
    return PROJECT_REGISTRY

@app.post("/projects/{project_id}/suggest-docs")
async def suggest_docs(project_id: str, create_pr: bool = False, owner_repo: Optional[str] = None):
    meta = PROJECT_REGISTRY.get(project_id)
    if not meta:
        raise HTTPException(status_code=404, detail="project_not_registered")
    last = meta.get("last_indexed_commit")
    # compute changed files since last index
    changed, _ = await run_in_threadpool(changed_files_since, project_id, last)
    if not changed:
        return {"status": "no_changes"}
    result = await suggest_and_maybe_pr(project_id, changed, create_pr=create_pr, owner_repo=owner_repo)
    return result

# @app.post("/ask")
# async def ask(b: AskBody):
#     if b.projects:
#         pids = b.projects
#     else:
#         pids = list(PROJECT_REGISTRY.keys())
#     if not pids:
#         raise HTTPException(status_code=400, detail="no_projects_registered")
#
#     hits = await run_in_threadpool(store.search_multi, pids, b.q, b.k)
#     result = await synthesize(b.q, hits)
#
#     # Ensure answer is a plain string (guard against model returning None or numbers)
#     answer_str = str(result.get("answer", ""))
#
#     # Build safe JSON response
#     body = {
#         "answer": answer_str,
#         "used_sources": result.get("used_sources", []),
#         "contexts": hits
#     }
#
#     return JSONResponse(content=body)

# @app.post("/ask")
# async def ask(b: AskBody):
#     if b.projects:
#         pids = b.projects
#     else:
#         pids = list(PROJECT_REGISTRY.keys())
#     if not pids:
#         raise HTTPException(status_code=400, detail="no_projects_registered")
#
#     hits = await run_in_threadpool(store.search_multi, pids, b.q, b.k)
#     result = await synthesize(b.q, hits)
#
#     return {
#         "answer": result["answer"],
#         "used_sources": result.get("used_sources", []),
#         "contexts": hits
#     }






# import os
# import logging
# from fastapi import FastAPI, HTTPException, Request
# from pydantic import BaseModel
# from typing import List, Optional
# import asyncio
#
# from repo_manager import clone_or_update_repo, changed_files_since, repo_path, list_files_in_repo
# from rag import VectorStore, build_docs, build_runbooks, build_source, synthesize
#
# LOG = logging.getLogger("uvicorn.error")
# REPOS_ROOT = os.getenv("REPOS_ROOT", "/data/repos")
# DEFAULT_BRANCH = os.getenv("DEFAULT_BRANCH", "main")
# # GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
# SSH_KEY_PATH = os.getenv("SSH_KEY_PATH")  # optional path to private key if using ssh
#
# app = FastAPI(title="RAG Multi-Project Indexer")
#
# # single vector store instance (persistent client)
# store = VectorStore(path=os.getenv("CHROMA_DIR", "./.chroma"))
#
# # small in-memory registry for projects (persist externally for production)
# PROJECT_REGISTRY = {}  # project_id -> metadata dict: {repo_url, branch, last_indexed_commit}
#
# class ProjectRegister(BaseModel):
#     name: str  # project_id
#     repo_url: str
#     branch: Optional[str] = None
#     token: Optional[str] = None  # optional per-request token
#
# class AskBody(BaseModel):
#     q: str
#     k: int = 6
#     projects: Optional[List[str]] = None  # list of project ids to search; if None search all registered
#
# @app.post("/projects")
# async def register_project(p: ProjectRegister):
#     project_id = p.name
#     branch = p.branch or DEFAULT_BRANCH
#     token = p.token or GITHUB_TOKEN
#     LOG.info("Registering project %s -> %s (branch=%s)", project_id, p.repo_url, branch)
#     try:
#         repo, head = clone_or_update_repo(project_id, p.repo_url, branch=branch, ssh_key_path=SSH_KEY_PATH, token=token)
#     except Exception as e:
#         LOG.exception("Failed to clone/update repo")
#         raise HTTPException(status_code=500, detail=f"clone_failed: {e}")
#
#     # initial full index (for first-time registration)
#     # collect source files and runbooks/docs if present in repo or fall back to expecting external DB
#     repo_root = repo_path(project_id)
#     # Heuristic: look for docs/ runbooks/ src/ directories, else index all files
#     source_files = []
#     for pth in list_files_in_repo(project_id):
#         if pth.endswith((".java", ".md", ".rst", ".adoc")):
#             source_files.append(pth)
#     # Read runbooks/docs if they exist in repo as markdown files under docs/ or runbooks/
#     docs_items = []
#     rb_items = []
#     src_items = []
#
#     # Build code chunks for files we detected
#     for fp in source_files:
#         full = repo_root / fp
#         try:
#             text = full.read_text(encoding="utf-8", errors="ignore")
#         except Exception:
#             text = ""
#         if fp.endswith(".java"):
#             src_items.append({"path": fp, "text": text})
#         else:
#             docs_items.append({"path": fp, "text": text})
#
#     # Upsert into project collection
#     to_upsert = []
#     to_upsert += build_docs(docs_items)
#     to_upsert += build_runbooks(rb_items)
#     to_upsert += build_source(src_items)
#
#     try:
#         store.upsert_project(project_id, to_upsert)
#     except Exception as e:
#         LOG.exception("Chroma upsert failed")
#         raise HTTPException(status_code=500, detail=f"index_failed: {e}")
#
#     PROJECT_REGISTRY[project_id] = {"repo_url": p.repo_url, "branch": branch, "last_indexed_commit": head}
#     return {"project_id": project_id, "commit": head, "indexed_chunks": len(to_upsert)}
#
# @app.get("/projects/{project_id}/reindex")
# async def reindex_project(project_id: str):
#     meta = PROJECT_REGISTRY.get(project_id)
#     if not meta:
#         raise HTTPException(status_code=404, detail="project_not_registered")
#     repo_url = meta["repo_url"]
#     branch = meta.get("branch", DEFAULT_BRANCH)
#     token = GITHUB_TOKEN
#     try:
#         repo, head = clone_or_update_repo(project_id, repo_url, branch=branch, ssh_key_path=SSH_KEY_PATH, token=token)
#     except Exception as e:
#         LOG.exception("Failed to clone/pull")
#         raise HTTPException(status_code=500, detail=str(e))
#
#     # Determine changed files since last index
#     last = meta.get("last_indexed_commit")
#     changed, new_head = changed_files_since(project_id, last)
#     LOG.info("Project %s changed files: %s", project_id, changed)
#
#     # Build items lists
#     repo_root = repo_path(project_id)
#     docs_items = []
#     rb_items = []
#     src_items = []
#
#     for fp in changed:
#         # skip binary files
#         if fp.endswith((".class", ".jar", ".png", ".jpg", ".exe")):
#             continue
#         full = repo_root / fp
#         if not full.exists():
#             continue
#         text = full.read_text(encoding="utf-8", errors="ignore")
#         if fp.endswith(".java"):
#             src_items.append({"path": fp, "text": text})
#         else:
#             docs_items.append({"path": fp, "text": text})
#
#     to_upsert = []
#     to_upsert += build_docs(docs_items)
#     to_upsert += build_runbooks(rb_items)
#     to_upsert += build_source(src_items)
#
#     try:
#         store.upsert_project(project_id, to_upsert)
#     except Exception as e:
#         LOG.exception("Chroma upsert failed")
#         raise HTTPException(status_code=500, detail=str(e))
#
#     meta["last_indexed_commit"] = new_head
#     return {"project_id": project_id, "new_commit": new_head, "indexed": len(to_upsert)}
#
# @app.post("/projects/webhook")
# async def projects_webhook(req: Request):
#     """
#     Receive a GitHub webhook payload (or forwarded webhook) and trigger reindex for the repo mentioned.
#     Expects the standard GitHub push payload; if repo full_name or repo.url present we map to project id if registered.
#     """
#     payload = await req.json()
#     # Try to discover repo url or full_name
#     repo = payload.get("repository", {}) or {}
#     full_name = repo.get("full_name")
#     html_url = repo.get("html_url") or repo.get("url")
#     ref = payload.get("ref")
#     # find registered project by repo_url match or by project id == full_name
#     matched = None
#     for pid, meta in PROJECT_REGISTRY.items():
#         if meta.get("repo_url") and (meta["repo_url"].endswith(full_name) or meta["repo_url"].endswith(html_url) or full_name == pid):
#             matched = pid
#             break
#         if pid == full_name:
#             matched = pid
#             break
#
#     if not matched:
#         # as a fallback attempt to register on the fly using full_name as project id and html_url if available
#         if full_name and html_url:
#             # compute candidate repo url from html_url if it's the https page; convert to git URL
#             repo_url = html_url
#             # naive mapping: https://github.com/owner/repo -> https://github.com/owner/repo.git
#             if repo_url.endswith("/"):
#                 repo_url = repo_url[:-1]
#             if repo_url.startswith("http") and not repo_url.endswith(".git"):
#                 repo_url = repo_url + ".git"
#             # register and return
#             LOG.info("Auto-registering project from webhook: %s -> %s", full_name, repo_url)
#             try:
#                 # call register_project to clone+index
#                 pr = ProjectRegister(name=full_name, repo_url=repo_url)
#                 return await register_project(pr)
#             except Exception as e:
#                 LOG.exception("Auto-register failed")
#                 raise HTTPException(status_code=500, detail=str(e))
#
#         raise HTTPException(status_code=404, detail="no_registered_project_found")
#
#     # trigger background reindex for matched project
#     asyncio.create_task(background_reindex(matched))
#     return {"status": "reindex_queued", "project_id": matched, "ref": ref}
#
# async def background_reindex(project_id: str):
#     try:
#         LOG.info("Background reindex start %s", project_id)
#         await reindex_project(project_id)
#         LOG.info("Background reindex finished %s", project_id)
#     except Exception:
#         LOG.exception("Background reindex failed for %s", project_id)
#
# @app.post("/ask")
# async def ask(b: AskBody):
#     # choose projects to search
#     if b.projects:
#         hits = store.search_multi(b.projects, b.q, k=b.k)
#     else:
#         # search across all registered projects
#         pids = list(PROJECT_REGISTRY.keys())
#         hits = store.search_multi(pids, b.q, k=b.k)
#     ans = await synthesize(b.q, hits)
#     return {"answer": ans, "contexts": hits}

# import os
# from fastapi import FastAPI
# from pydantic import BaseModel
# import httpx
#
# from rag import VectorStore, build_docs, build_runbooks, build_source, synthesize
#
# # Base URL for your Java app
# JAVA_BASE = os.getenv("JAVA_BASE", "http://localhost:8080")
#
# # Initialize FastAPI + Chroma vector store
# app = FastAPI(title="RAG Wiki for Java Repo")
# store = VectorStore(path="./.chroma", collection="java-wiki")
#
#
# class AskBody(BaseModel):
#     q: str  # user question
#     k: int = 6  # number of chunks to retrieve
#
#
# # @app.get("/reindex")
# # async def reindex():
# #     """
# #     Fetch docs, runbooks, and Java source from the Java app
# #     and index them into the local Chroma vector store.
# #     """
# #     docs_url = f"{JAVA_BASE}/admin/export/docs"
# #     rb_url = f"{JAVA_BASE}/admin/export/runbooks"
# #     src_url = f"{JAVA_BASE}/admin/export/source"
# #
# #     async with httpx.AsyncClient(timeout=90.0) as client:
# #         r1 = await client.get(docs_url)
# #         r2 = await client.get(rb_url)
# #         r3 = await client.get(src_url)
# #         for r in (r1, r2, r3):
# #             r.raise_for_status()
# #         docs_items = r1.json().get("items", [])
# #         rb_items = r2.json().get("items", [])
# #         src_items = r3.json().get("items", [])
# #
# #     to_upsert = []
# #     to_upsert += build_docs(docs_items)
# #     to_upsert += build_runbooks(rb_items)
# #     to_upsert += build_source(src_items)
# #
# #     store.upsert(to_upsert)
# #
# #     return {
# #         "status": "ok",
# #         "docs_chunks": sum(1 for d in to_upsert if d["meta"]["kind"] == "file"),
# #         "runbook_chunks": sum(1 for d in to_upsert if d["meta"]["kind"] == "runbook"),
# #         "code_chunks": sum(1 for d in to_upsert if d["meta"]["kind"] == "code"),
# #         "total": len(to_upsert),
# #     }
# #
# #
# # @app.post("/ask")
# # async def ask(b: AskBody):
# #     ctx = store.search(b.q, b.k)
# #     answer = await synthesize(b.q, ctx)   # async
# #     return {"answer": answer, "contexts": ctx}
#
# @app.get("/reindex")
# async def reindex():
#     """
#     Fetch docs, runbooks, and Java source from the Java app and index them.
#     Returns counts or an error payload.
#     """
#     docs_url = f"{JAVA_BASE}/admin/export/docs"
#     rb_url = f"{JAVA_BASE}/admin/export/runbooks"
#     src_url = f"{JAVA_BASE}/admin/export/source"
#
#     try:
#         async with httpx.AsyncClient(timeout=90.0) as client:
#             r1 = await client.get(docs_url); r1.raise_for_status()
#             r2 = await client.get(rb_url);   r2.raise_for_status()
#             r3 = await client.get(src_url);  r3.raise_for_status()
#             docs_items = r1.json().get("items", [])
#             rb_items = r2.json().get("items", [])
#             src_items = r3.json().get("items", [])
#     except Exception as e:
#         return {
#             "status": "error_fetch",
#             "message": str(e),
#             "java_base": JAVA_BASE,
#             "docs_url": docs_url,
#             "runbooks_url": rb_url,
#             "source_url": src_url,
#         }
#
#     to_upsert = []
#     to_upsert += build_docs(docs_items)
#     to_upsert += build_runbooks(rb_items)
#     to_upsert += build_source(src_items)
#
#     try:
#         store.upsert(to_upsert)
#     except Exception as e:
#         return {"status": "error_upsert", "message": str(e), "total": len(to_upsert)}
#
#     return {
#         "status": "ok",
#         "counts": {
#             "docs": sum(1 for d in to_upsert if d["meta"]["kind"] == "file"),
#             "runbooks": sum(1 for d in to_upsert if d["meta"]["kind"] == "runbook"),
#             "code": sum(1 for d in to_upsert if d["meta"]["kind"] == "code"),
#             "total": len(to_upsert),
#         },
#     }
#
#
# # @app.post("/ask")
# # async def ask(b: AskBody):
# #     """
# #     Ask a question: retrieve relevant chunks and call synthesize() (async).
# #     """
# #     ctx = store.search(b.q, b.k)
# #     answer = await synthesize(b.q, ctx)
# #     return {"answer": answer, "contexts": ctx}
#
# from cachetools import TTLCache
# cache = TTLCache(maxsize=1000, ttl=3600)
#
# @app.post("/ask")
# async def ask(b: AskBody):
#     """
#     Ask a question: retrieve relevant chunks and call synthesize() (async).
#     Uses in-memory cache to avoid repeated Ollama calls.
#     """
#     key = f"{b.q.strip().lower()}::{b.k}"
#
#     # Cache hit — return instantly
#     if key in cache:
#         cached = cache[key]
#         return {"answer": cached["answer"], "contexts": cached["contexts"], "cached": True}
#
#     # Cache miss — compute new answer
#     ctx = store.search(b.q, b.k)
#     answer = await synthesize(b.q, ctx)
#
#     # Store in cache
#     cache[key] = {"answer": answer, "contexts": ctx}
#
#     # Return response
#     return {"answer": answer, "contexts": ctx, "cached": False}
#
