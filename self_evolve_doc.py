import os
import time
import logging
from typing import List, Dict, Optional
import httpx
from pathlib import Path
from git import Repo
import json

from repo_manager import repo_path, changed_files_since, clone_or_update_repo
from rag import chunk_markdown  # reuse your chunking utility if available

LOG = logging.getLogger("self_evolver")

OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", None)  # used for PR creation (optional)
REPOS_ROOT = Path(os.getenv("REPOS_ROOT", "/data/repos"))

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

async def _ollama_generate(prompt: str, timeout: int = 120) -> str:
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.post(f"{OLLAMA_BASE}/api/generate",
                              json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False})
        r.raise_for_status()
        return (r.json() or {}).get("response", "").strip()

def summarize_changes_text(changed_files: List[str], project_id: str) -> str:
    """
    Create a short combined representation of changed files (path + small snippet) used in the prompt.
    """
    repo_root = repo_path(project_id)
    parts = []
    for p in changed_files:
        full = repo_root / p
        text = _read_text(full)
        snippet = "\n".join([ln for ln in text.splitlines()[:20]])  # top of file
        parts.append(f"FILE: {p}\n{snippet}\n---\n")
    return "\n\n".join(parts)

async def generate_doc_suggestion(project_id: str, changed_files: List[str]) -> Dict:
    """
    Returns a dict:
      {
        "suggested_title": "...",
        "patch": "new content for docs/MAP.md or patch text",
        "summary": "...",
        "suggested_branch": "auto/docs/update-<ts>"
      }
    """
    if not changed_files:
        return {"summary": "No changed files detected", "patch": "", "suggested_title": "", "suggested_branch": ""}

    summary_text = summarize_changes_text(changed_files, project_id)
    # Build prompt for LLM
    prompt = f"""
You are a code-aware documentation assistant. Given a list of changed source files and short snippets, produce:
1) A short summary of what changed (3-6 bullets).
2) A suggested update to the project's docs/MAP.md (provide a markdown fragment that updates the "Changelog" and "Key packages" sections if applicable).
3) A short PR title recommended.

Respond as JSON with keys: summary, pr_title, markdown_patch.

Changed files and snippets:
{summary_text}

Important constraints:
- Only include facts you can infer from the snippets.
- Keep the markdown fragment small (under 300 lines).
- Provide the JSON only and nothing else.
"""
    try:
        text = await _ollama_generate(prompt, timeout=120)
    except Exception as e:
        LOG.exception("Ollama generation failed: %s", e)
        return {"summary": f"LLM error: {e}", "patch": "", "suggested_title": "", "suggested_branch": ""}

    # try to parse JSON out of the LLM response (it should be JSON)
    # be tolerant: extract first JSON object
    import re
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        # fallback: wrap text into summary
        return {"summary": text.strip(), "patch": text.strip(), "suggested_title": f"docs: update MAP for {project_id}", "suggested_branch": f"auto/docs/update-{int(time.time())}"}
    try:
        payload = json.loads(m.group(0))
        return {
            "summary": payload.get("summary", "") or payload.get("summary_text", ""),
            "patch": payload.get("markdown_patch") or payload.get("patch") or payload.get("markdown") or "",
            "suggested_title": payload.get("pr_title") or payload.get("title") or f"docs: update MAP for {project_id}",
            "suggested_branch": f"auto/docs/update-{int(time.time())}"
        }
    except Exception:
        return {"summary": text.strip(), "patch": text.strip(), "suggested_title": f"docs: update MAP for {project_id}", "suggested_branch": f"auto/docs/update-{int(time.time())}"}

def create_branch_and_commit(project_id: str, branch_name: str, file_path: str, new_content: str, author_name="rag-bot", author_email="noreply@example.com"):
    """
    Use GitPython to create a branch, write file, commit and push.
    Requires the repo to have remotes configured and authentication to work (SSH or token).
    Returns True on success.
    """
    path = repo_path(project_id)
    repo = Repo(str(path))
    origin = repo.remotes.origin

    # create new branch from HEAD
    repo.git.checkout('HEAD', b=branch_name)

    target = path / file_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new_content, encoding="utf-8")

    repo.index.add([str(target.relative_to(path))])
    repo.index.commit(f"Auto-update docs: {branch_name}", author=author_name)
    try:
        # Push branch - this will use the configured remote auth (GIT_SSH_COMMAND or token)
        origin.push(refspec=f"{branch_name}:{branch_name}")
        return True
    except Exception as e:
        LOG.exception("git push failed: %s", e)
        return False

def create_github_pr(owner_repo: str, head_branch: str, base_branch: str = "main", title: str = "", body: str = "") -> Optional[str]:
    """
    Create a GitHub PR using the REST API. owner_repo is 'owner/repo'. Requires GITHUB_TOKEN env var.
    Returns PR URL or None.
    """
    if not GITHUB_TOKEN:
        LOG.warning("GITHUB_TOKEN not set; skipping PR creation")
        return None
    api = f"https://api.github.com/repos/{owner_repo}/pulls"
    headers = {"Authorization": f"token {GITHUB_TOKEN}", "Accept": "application/vnd.github.v3+json"}
    payload = {"title": title or "Docs update", "head": head_branch, "base": base_branch, "body": body or "Auto-generated docs update suggestion"}
    try:
        r = httpx.post(api, headers=headers, json=payload, timeout=30.0)
        r.raise_for_status()
        js = r.json()
        return js.get("html_url")
    except Exception as e:
        LOG.exception("create PR failed: %s", e)
        return None

async def suggest_and_maybe_pr(project_id: str, changed_files: List[str], create_pr: bool = False, owner_repo: Optional[str] = None) -> Dict:
    """
    Main orchestrator: generate suggestion, optionally open branch+commit+PR.
    Returns a dict with suggestion details and PR url if created.
    """
    suggestion = await generate_doc_suggestion(project_id, changed_files)
    patch = suggestion.get("patch", "")
    branch = suggestion.get("suggested_branch", f"auto/docs/update-{int(time.time())}")

    result = {
        "project_id": project_id,
        "summary": suggestion.get("summary"),
        "suggested_branch": branch,
        "suggested_title": suggestion.get("suggested_title"),
        "patch": patch,
        "pr_url": None,
        "commit_pushed": False
    }

    if not patch:
        return result

    if create_pr:
        # write patch to docs/MAP.md by replacing "Changelog" section (naive: append the patch)
        file_path = "docs/MAP.md"
        # clone_or_update_repo must have been used to obtain repo earlier; repo already exists under REPOS_ROOT
        # commit and push branch
        ok = create_branch_and_commit(project_id, branch, file_path, patch)
        result["commit_pushed"] = ok
        if ok and owner_repo:
            pr_url = create_github_pr(owner_repo, head_branch=branch, title=suggestion.get("suggested_title"), body=suggestion.get("summary"))
            result["pr_url"] = pr_url
    return result