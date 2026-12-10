# Deployment Guide

## Where is it deployed?

| Part | Where | Cost |
|---|---|---|
| Frontend (`web/` – HTML/CSS/JS) + Backend (`server/` – FastAPI + RAG) | **Hugging Face Spaces** (Docker, free "CPU basic": 2 vCPU, 16 GB RAM), one container serves both | Free |
| LLM | **Groq API** (`openai/gpt-oss-120b`, fallback `gpt-oss-20b`) | Free tier, rate-limited |
| Web-search fallback | **Tavily** (optional) | Free tier, limited monthly credits |

Live link (after you run the deploy command below):

```
https://<your-hf-username>-ai-data-analysis-agent.hf.space
```
For username `kantalaxmiroy`: **https://kantalaxmiroy-ai-data-analysis-agent.hf.space**
Dashboard / logs: https://huggingface.co/spaces/kantalaxmiroy/ai-data-analysis-agent

Anyone with the link can use it – no login needed.

## How to deploy / update

1. Create a Hugging Face token with **Write** permission: https://huggingface.co/settings/tokens
2. Run:
   ```powershell
   $env:HF_TOKEN = "hf_xxx"
   .\venv\Scripts\python.exe deploy_hf.py
   ```
   It creates the Space, stores `GROQ_API_KEY` / `TAVILY_API_KEY` from `.env` as private secrets, and uploads the code.
3. Wait ~5–10 min for the first Docker build (Space page shows "Building" → "Running").
4. Re-run the same command whenever you change the code.

Keys are never uploaded as files (`.env` is excluded); they are Space *secrets* (Space → Settings → Variables and secrets).

## Will it cost money if many people use it?

**Hosting: no.** The free Space stays free no matter how many visitors; if it is too busy it just gets slow.

**The part that can limit you is the API quota, not hosting:**
- Every visitor's questions use *your* Groq key. Groq's free tier has request/token limits; when many people chat, some will see errors until the limit resets. It does not charge you automatically unless you upgrade to a paid Groq plan yourself.
- Tavily's free tier has a monthly credit cap; after that web-search fallback stops working (answers from the dataset still work).
- Built-in protection: each IP is limited to 30 messages / 10 min and 15 uploads / 10 min (`server/owner.py`).

**Things to know on the free tier**
- The Space sleeps after ~48 h with no visitors and wakes on the next visit (≈1 min).
- Storage is temporary: uploaded files and chats are erased when the Space restarts or is rebuilt.
- Free CPU is slow for very large files (limit is 50 MB, `MAX_UPLOAD_MB`).

**If it becomes popular** you can (all optional, all paid): upgrade the Space hardware / add persistent storage in HF settings, or move the Groq key to a paid plan. Check current prices on huggingface.co/pricing and console.groq.com before upgrading – plans change.

## Run locally

```bash
python run.py            # http://localhost:8000
docker compose up --build  # http://localhost:7860
```
