import sys
print('=== Import Verification ===')

try:
    from rag.persistence import save_chat_history, load_chat_history, now_iso
    print('OK  rag.persistence')
except Exception as e:
    print(f'FAIL rag.persistence: {e}')

try:
    from rag.reranker import rerank_docs
    print('OK  rag.reranker')
except Exception as e:
    print(f'FAIL rag.reranker: {e}')

try:
    from rag.query_rewriter import rewrite_query, generate_hyde, needs_web_search
    print('OK  rag.query_rewriter')
except Exception as e:
    print(f'FAIL rag.query_rewriter: {e}')

try:
    from rag.retriever import build_rag_chain, ask_streaming
    print('OK  rag.retriever')
except Exception as e:
    print(f'FAIL rag.retriever: {e}')

try:
    from tavily import TavilyClient
    print('OK  tavily')
except Exception as e:
    print(f'FAIL tavily: {e}')

try:
    from core.config import TAVILY_API_KEY, ENABLE_WEB_SEARCH, CHAT_HISTORY_DIR
    key_status = "SET" if TAVILY_API_KEY else "MISSING"
    print(f'OK  config | TAVILY_KEY={key_status} | WEB_SEARCH={ENABLE_WEB_SEARCH} | CHAT_DIR={CHAT_HISTORY_DIR}')
except Exception as e:
    print(f'FAIL config: {e}')

try:
    from ui.chatbot import render_chatbot
    print('OK  ui.chatbot')
except Exception as e:
    print(f'FAIL ui.chatbot: {e}')

print()
print('=== needs_web_search() test ===')
from rag.query_rewriter import needs_web_search
tests = [
    'who win 2026 worldcup final',
    'what is the average score',
    'latest news about world cup',
    'which team won the champion trophy',
    'how many null values',
]
for t in tests:
    result = needs_web_search(t)
    print(f'  {result} | {t!r}')
