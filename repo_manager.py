# repo_manager.py
import os
import shutil
from pathlib import Path
from git import Repo, GitCommandError
import logging

LOG = logging.getLogger("repo_manager")

REPOS_ROOT = Path(os.getenv("REPOS_ROOT", "/data/repos"))

def repo_path(project_id: str) -> Path:
    p = REPOS_ROOT / project_id
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

def clone_or_update_repo(project_id: str, repo_url: str, branch: str = "main", ssh_key_path: str | None = None, token: str | None = None):
    """
    Clone or pull a repo for project_id. Returns Repo object and latest commit sha.
    Supports:
      - HTTPS with a token (set token parameter - will rewrite URL temporarily)
      - SSH (ssh_key_path provided should be path to private key; we set GIT_SSH_COMMAND env var)
    """
    path = repo_path(project_id)
    env = None
    use_temp_url = False
    if token and repo_url.startswith("https://"):
        # inject token into URL: https://<token>@github.com/owner/repo.git
        # do NOT log the token
        protocol_removed = repo_url[len("https://"):]
        repo_url_with_token = f"https://{token}@{protocol_removed}"
        use_temp_url = True
    else:
        repo_url_with_token = repo_url

    if ssh_key_path:
        env = os.environ.copy()
        env["GIT_SSH_COMMAND"] = f"ssh -i {ssh_key_path} -o StrictHostKeyChecking=no"

    if not path.exists():
        LOG.info("Cloning %s -> %s", repo_url, path)
        try:
            repo = Repo.clone_from(repo_url_with_token, str(path), branch=branch, env=env)
        except GitCommandError as e:
            # cleanup partial clone
            if path.exists():
                try:
                    shutil.rmtree(path)
                except Exception:
                    pass
            raise
    else:
        repo = Repo(str(path))
        try:
            origin = repo.remotes.origin
            # fetch and reset to remote branch HEAD
            origin.fetch(env=env)
            repo.git.checkout(branch)
            origin.pull(branch, env=env)
        except Exception as e:
            LOG.warning("Failed to pull %s: %s (will attempt local repo use)", repo.working_tree_dir, e)

    head = repo.head.commit
    return repo, head.hexsha

def list_files_in_repo(project_id: str):
    root = repo_path(project_id)
    files = []
    for p in root.rglob("*"):
        if p.is_file() and ".git" not in p.parts:
            files.append(str(p.relative_to(root)))
    return files

def changed_files_since(project_id: str, since_sha: str):
    """
    Return list of changed file paths in most recent commit(s) since given sha (inclusive).
    If since_sha is None, return all files.
    """
    path = repo_path(project_id)
    repo = Repo(str(path))
    head = repo.head.commit
    if not since_sha:
        return list_files_in_repo(project_id), head.hexsha

    # If commit not found, return all
    try:
        since = repo.commit(since_sha)
    except Exception:
        return list_files_in_repo(project_id), head.hexsha

    # Get diff between since..HEAD
    changed = set()
    try:
        commits = list(repo.iter_commits(f"{since_sha}..{head.hexsha}"))
        # If no commits in range (maybe since == head) return empty
        if not commits:
            return [], head.hexsha
        for c in commits:
            for d in c.diff(c.parents[0] if c.parents else None, create_patch=False):
                p = d.b_path or d.a_path
                if p:
                    changed.add(p)
    except Exception:
        # fallback: return all files
        return list_files_in_repo(project_id), head.hexsha

    # ensure paths exist
    return list(changed), head.hexsha
