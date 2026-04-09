from rag_chain import RAGChain
from document_processor import DocumentProcessor
from embedding_indexer import EmbeddingIndexer

class Chatbot:
    def __init__(self, rag_chain):
        self.rag_chain = rag_chain
    
    #tao response
    def get_response(self, user_input):
        try:
            response = self.rag_chain.ask(user_input)
            return response
        except Exception as e:
            return f"An error occurred: {str(e)}"
        
if __name__ == "__main__":
    processor = DocumentProcessor("data")
    documents = processor.load_pdf()
    chunk = processor.split_documents(documents)
    
    indexer = EmbeddingIndexer()
    vectorstore = indexer.create_vectorstores(chunk)
    
    rag_chain = RAGChain(vectorstore)
    
    chatbot = Chatbot(rag_chain)
    
    print("Chatbot ready! Type 'exit or quite or bye' to quit.\n")
    while True:
        query = input("You: ")
        if query.lower() in ['exit', "quite", "bye"]:
            break
        result = chatbot.get_response(query)
        print(f"Chatbot: {result}")
            