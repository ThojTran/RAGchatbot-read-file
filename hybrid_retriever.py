from rank_bm25 import BM25Okapi
from document_processor import DocumentProcessor
from langchain_community.vectorstores import FAISS
from embedding_indexer import EmbeddingIndexer

class HybridRetriever: 
    def __init__(self, docs, vectorstore):
        self.docs = docs # lưu lại để sau còn lấy content
        self.vectorstore = vectorstore # FAISS đã có sẵn, không tạo lại
        # BM25 cần list token của từng chunk
        tokenized = [doc.page_content.lower().split() for doc in docs]
        self.bm25 = BM25Okapi(tokenized)
    def retrieve(self, query, k= 10):
        # FAISS: lấy top k docs + rank của chúng
        faiss_docs = self.vectorstore.similarity_search(query, k=k)
        
        # BM25: lấy scores cho tất cả docs, tìm top k index
        bm25_scores = self.bm25.get_scores(query.lower().split())
        
        # dùng sorted + enumerate để lấy top k index
        ranked_indices =sorted(enumerate(bm25_scores), key=lambda x : x[1], reverse= True)
        
        rrf_scores = {}  # key = index của doc trong self.docs

        # Cộng điểm từ FAISS
        # faiss_docs là list doc, dùng enumerate để có rank (0,1,2,...)
        for rank, doc in enumerate(faiss_docs):
        # tìm index của doc này trong self.docs
            for idx, d in enumerate(self.docs):
                if d.page_content == doc.page_content:
                    rrf_scores[idx] = rrf_scores.get(idx, 0) + 1/(rank + 60)
                    break

        # Cộng điểm từ BM25
        # ranked_indices là [(index, score), ...] đã sort
        for rank, (idx, score) in enumerate(ranked_indices[:k]):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1/(rank + 60)

        # Sort theo RRF score và lấy top k docs
        sorted_idx = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
        top_docs = [self.docs[i] for i in sorted_idx[:k]]

        return top_docs
