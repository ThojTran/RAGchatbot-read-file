# RAG Chatbot
 
A question-answering chatbot that uses Retrieval-Augmented Generation (RAG) to answer questions based on uploaded PDF documents.

## How it works
 
```
PDF Upload → Text Chunking → Embedding → FAISS Vector Store → Retrieve → Claude LLM → Answer
```
1. User uploads a PDF file
2. Text is split into chunks (500 tokens, 50 overlap)
3. Chunks are embedded using `all-MiniLM-L6-v2` (HuggingFace)
4. Embeddings are stored in FAISS vector store
5. On each query, top-k relevant chunks are retrieved
6. Claude (claude-haiku) generates an answer based on retrieved context

## Project Structure
 
```
project-chatbot/
├── app.py                  # Streamlit UI
├── chatbot.py              # Chatbot class
├── rag_chain.py            # RAG pipeline (retrieve + generate)
├── document_processor.py   # PDF loading and chunking
├── embedding_indexer.py    # Embedding and vector store
├── data/                   # PDF files
├── .env                    # API keys
└── requirements.txt
```
## Setup
 
```bash
# 1. Clone and create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Mac/Linux
 
# 2. Install dependencies
pip install -r requirements.txt
 
# 3. Add API key to .env
ANTHROPIC_API_KEY=sk-ant-...
 
# 4. Run
streamlit run app.py
```
