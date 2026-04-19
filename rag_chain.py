from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from document_processor import DocumentProcessor
from embedding_indexer import EmbeddingIndexer
from sentence_transformers import CrossEncoder
from hybrid_retriever import HybridRetriever
import os


load_dotenv()

class RAGChain:
    def __init__(self, docs ,vectorstore):
        self.retriever = HybridRetriever(docs, vectorstore) # thay vectorstore vao docs de lay content, vectorstore de lay top-k
        # dùng 1 model nữa là crossencode -> nó giúp chọn top 3(chậm và chính xác)
        self.crossencode = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.llm = ChatAnthropic(
            model="claude-haiku-4-5-20251001",
            temperature=0,
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )    
    def ask(self, query, chat_history = []):
        docs = self.retriever.retrieve(query, k=10)

        valid_docs = []
        pairs = []
        for doc in docs:
            content = getattr(doc, "page_content", None)
            if isinstance(content, str) and content.strip():
                valid_docs.append(doc)
                pairs.append((str(query), content))

        if not pairs:
            raise ValueError("No valid document text available for reranking.")

        scores = self.crossencode.predict(pairs)
        scored_docs = list(zip(scores, valid_docs))        # [(0.8, doc1), (0.3, doc2), ...]
        scored_docs.sort(key=lambda x: x[0], reverse=True)  # sort điểm cao → thấp
        top3 = scored_docs[:3]                       # lấy top 3
        context = "\n".join([doc.page_content for score, doc in top3])
        
        message = [] # tạo list message để lưu 
        # tạo message cho LLM, trong đó có phần context và câu hỏi. LLM sẽ trả lời dựa trên context này.
        message.append({
            "role": "user",
            "content": f"""Answer based ONLY on the context below.
                    Answer in the same language as the question.
Context:
{context}"""
        })
        message.append({
            "role": "user",
            "content": "Understood. I will answer based only on the provided context."
        })

        # thêm lịch sử chat
        for msg in chat_history:
            message.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        # thêm câu hỏi hiện tại của user
        message.append({
            "role": "user",
            "content": query
        })
        
        response = self.llm.invoke(message)
        return response.content # trả về string answer/ Khi nào trả về context, khi mà mình debug. 
    