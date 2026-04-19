import os 
import re
from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import WikipediaLoader
from langchain_core.documents import Document
import io
from pypdf import PdfReader

# xu ly DL tho bang cach load -> chuck -> Embediing -> luu vector DB 
class DocumentProcessor:
    def __init__(self, data_dir):
        self.data_dir = data_dir
    # làm sạch văn bản lại 
    def clean_data(self, text): 
        # Nối từ bị gạch nối cuối dòng
        text = re.sub(r'-\n', '', text)
        # Nối dòng đơn lẻ (không phải đoạn mới)
        text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
        # Xóa khoảng trắng thừa
        text = re.sub(r' +', ' ', text)
        return text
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
            docs = loader.load()
            for doc in docs:
                doc.page_content = self.clean_data(doc.page_content)
            pdf_files.extend(docs)
    
    def load_pdf_from_bytes(self, pdf_bytes, filename="uploaded.pdf"):
        pdf_file = io.BytesIO(pdf_bytes)
        reader = PdfReader(pdf_file)
        docs = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                text = self.clean_data(text)
                doc = Document(page_content=text, metadata={"source": filename, "page": page_num + 1})
                docs.append(doc)
        return docs
    
    def load_web(self, url):
        loader = WebBaseLoader(url) # dùng WebBaseLoader
        docs = loader.load()
        for doc in docs:
            doc.page_content = self.clean_data(doc.page_content) # trả về list documents như load_pdf()
        return docs
    
    def load_wikipedia(self, topic, lang="en"):
        loader = WikipediaLoader(query=topic, lang=lang, doc_content_chars_max = 5000) # dùng WikipediaLoader và giới hạn số ký tự của nội dung trang Wikipedia
        docs = loader.load()
        for doc in docs:
            doc.page_content = self.clean_data(doc.page_content) # cắt nội dung nếu vượt quá giới hạn
        return docs
    #chuck du lieu ra dat no la 500 tu de dam bao hieu ngu canh
    def split_documents(self, documents, chunk_size = 800, chunk_overlap = 100): #lap lại 50 ky tu duy tri lien tuc
        splitter = RecursiveCharacterTextSplitter(
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap,
            separators = ["\n\n", "\n", ".", " ", ""]
        )
        return splitter.split_documents(documents) # nos thuc hien hanh dong split do
