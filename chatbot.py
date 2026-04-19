from rag_chain import RAGChain
from document_processor import DocumentProcessor
from embedding_indexer import EmbeddingIndexer

class Chatbot:
    def __init__(self, rag_chain):
        self.rag_chain = rag_chain
    
    #tao response
    def get_response(self, user_input, chat_history = []):
        try:
            response = self.rag_chain.ask(user_input, chat_history)
            return response
        except Exception as e:
            return f"An error occurred: {str(e)}"
        
            