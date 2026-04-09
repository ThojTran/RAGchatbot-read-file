import os 
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_text_splitters import CharacterTextSplitter

# xu ly DL tho bang cach load -> chuck -> Embediing -> luu vector DB 
class DocumentProcessor:
    def __init__(self, data_dir):
        self.data_dir = data_dir
# load DL
    def load_pdf(self):
        # làm 1 cái function tự động đọc file pdf
        files = os.listdir(self.data_dir)
        pdf_files = []
        for f in files:
            file_path = os.path.join(self.data_dir, f)
            if f.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            elif f.endswith(".txt"):
                loader = TextLoader(file_path)
            else:
                continue
        
            print(f"Loading: {f}")
            pdf_files.extend(loader.load())
        return pdf_files
    #chuck du lieu ra dat no la 500 tu de dam bao hieu ngu canh
    def split_documents(self, documents, chunk_size = 500, chunk_overlap = 50): #lap lại 50 ky tu duy tri lien tuc
        splitter = CharacterTextSplitter(
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap
        )
        return splitter.split_documents(documents) # nos thuc hien hanh dong split do
    