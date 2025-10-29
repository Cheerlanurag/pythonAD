# 📘 ChatGPT PDF Assistant

Upload a PDF and chat with it. Uses Streamlit + LangChain. Defaults to Chroma vector store to avoid native builds.

## Quick start

```powershell
cd C:\Users\anura\pythonAD\chatgpt_pdf_assistant
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Optional: enable OpenAI (better answers)
# $env:OPENAI_API_KEY = "sk-..."  # set before running Streamlit

streamlit run app.py
```

## Notes
- Without an OpenAI key, it uses local embeddings (sentence-transformers) and returns relevant excerpts or keyword matches.
- For best results, set `OPENAI_API_KEY` and it will use `gpt-3.5-turbo` via LangChain.
- Uses Chroma (chromadb) for vector storage; no FAISS needed.
