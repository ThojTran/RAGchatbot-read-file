from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from document_processor import DocumentProcessor

class EmbeddingIndexer:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
        
    # tạo vetor để  nhúng dữ liệu qua
    def create_vectorstores(self,texts):
        vectorstore = FAISS.from_documents(texts, self.embeddings)
        return vectorstore
    