from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from document_processor import DocumentProcessor
from embedding_indexer import EmbeddingIndexer
import os

load_dotenv()

class RAGChain:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = ChatAnthropic(
            model="claude-haiku-4-5-20251001",
            temperature=0,
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )    
    def ask(self, query):
        docs = self.vectorstore.similarity_search(query, k=2)

        context = "\n".join([doc.page_content for doc in docs])

        prompt = f"""Answer based ONLY on the context below.

Context:
{context}

Question: {query}

Answer:"""
        response = self.llm.invoke(prompt)
        return response.content # trả về string 
    