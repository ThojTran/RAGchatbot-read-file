from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from document_processor import DocumentProcessor

class EmbeddingIndexer:
    _embeddings_cache = None # CHIA SẺ MODEL
    
    def __init__(self):
        if EmbeddingIndexer._embeddings_cache is None:   # Chỉ load 1 lần!
            EmbeddingIndexer._embeddings_cache = HuggingFaceEmbeddings(model_name = "BAAI/bge-m3")
        self.embeddings = EmbeddingIndexer._embeddings_cache # Dùng lại
        
    # tạo vetor để nhúng dữ liệu qua FAISS để lấy top-k vetor cao nhất
    def create_vectorstores(self,texts):
        vectorstore = FAISS.from_documents(texts, self.embeddings)
        return vectorstore
    
    