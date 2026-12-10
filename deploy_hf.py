"""
deploy_hf.py – one-command free deploy to a Hugging Face Space (Docker SDK).

Usage (PowerShell):
    $env:HF_TOKEN = "hf_xxx"          # a token with *Write* permission
    python deploy_hf.py               # creates / updates the Space

Re-run any time to push a new version. Secrets (GROQ_API_KEY, TAVILY_API_KEY)
are read from your local .env and stored as Space *secrets* (never uploaded as
files). The live URL is printed at the end.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
SPACE_NAME = os.getenv("SPACE_NAME", "ai-data-analysis-agent")

INCLUDE = ["core", "data", "rag", "server", "utils", "web",
           "run.py", "requirements-deploy.txt", "Dockerfile", ".dockerignore"]

README = """---
title: AI Data Analysis Agent
emoji: 📊
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

Upload a CSV / Excel file and get instant insights, charts and a Hybrid-RAG
(BM25 + FAISS) chatbot powered by Groq.
"""


def main() -> int:
    token = os.getenv("HF_TOKEN")
    if not token:
        print("Set HF_TOKEN to a Hugging Face token with WRITE permission first.")
        return 1
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"

    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    env = dotenv_values(ROOT / ".env")
    for key in ("GROQ_API_KEY", "TAVILY_API_KEY"):
        if env.get(key):
            api.add_space_secret(repo_id, key, env[key])
    for key in ("GROQ_MODEL", "GROQ_FALLBACK_MODEL", "LLM_TEMPERATURE",
                "LLM_MAX_TOKENS", "FAISS_TOP_K", "CHUNK_SIZE", "MAX_UPLOAD_MB"):
        if env.get(key):
            api.add_space_variable(repo_id, key, env[key])

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in INCLUDE:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, stage / name,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                shutil.copy2(src, stage / name)
        (stage / "README.md").write_text(README, encoding="utf-8")
        api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="space",
                          commit_message="Deploy AI Data Analysis Agent")

    host = f"{user}-{SPACE_NAME}".lower().replace("_", "-")
    print(f"\nDeployed. First build takes ~5-10 min.\n"
          f"  Status : https://huggingface.co/spaces/{repo_id}\n"
          f"  Live   : https://{host}.hf.space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
