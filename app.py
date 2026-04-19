import streamlit as st
import os
import sys
from document_processor import DocumentProcessor
from embedding_indexer import EmbeddingIndexer
from rag_chain import RAGChain
from chatbot import Chatbot


@st.cache_resource
# Khởi tạo chatbot và lưu trữ trong cache để tránh khởi tạo lại mỗi lần có tương tác mới
def initialize_chatbot(source_type, input_value):
    if source_type == "PDF Local":
        processor = DocumentProcessor("")  # Không cần data_dir
        documents = processor.load_pdf_from_bytes(input_value.read(), input_value.name)
    elif source_type == "Website URL":
        processor = DocumentProcessor(input_value)  # input_value là URL
        documents = processor.load_web(input_value)  # Giả sử bạn đã thêm method này
    elif source_type == "Wikipedia":
        processor = DocumentProcessor(input_value)  # input_value là topic
        documents = processor.load_wikipedia(input_value)  # Giả sử bạn đã thêm method này
    else:
        raise ValueError("Unsupported source type")
    
    chunk = processor.split_documents(documents)
    indexer = EmbeddingIndexer()
    vectorstore = indexer.create_vectorstores(chunk)
    rag_chain = RAGChain(docs=chunk, vectorstore=vectorstore) # truyen chunk de lay content
    return Chatbot(rag_chain)


def main():
    """Main function for Streamlit app"""
    st.set_page_config(page_title="RAG Chatbot", layout="wide")
    st.title("RAG Chatbot")

    source_type = st.selectbox("Chọn nguồn", ["PDF Local", "Website URL", "Wikipedia"])

    input_value = None # Biến này sẽ lưu trữ giá trị đầu vào từ người dùng
    if source_type == "Website URL":
        input_value = st.text_input("Nhập URL")
    elif source_type == "Wikipedia":
        input_value = st.text_input("Nhập chủ đề")
    elif source_type == "PDF Local":
        input_value = st.file_uploader("Chọn file PDF", type=["pdf"])
        
    if st.button("Khởi tạo Chatbot") and input_value:
        with st.spinner("Đang khởi tạo chatbot..."):
            try: 
                st.session_state.chatbot = initialize_chatbot(source_type, input_value)
                st.session_state.messages = [] # Khởi tạo lại lịch sử tin nhắn khi khởi tạo chatbot mới
                st.success("Chatbot đã sẵn sàng")
            except Exception as e:
                st.error(f"Error occurred: {e}")

    # Phần chat chỉ hiển thị nếu chatbot đã được khởi tạo
    if 'chatbot' in st.session_state:
        for message in st.session_state.messages:
            st.chat_message(message["role"]).markdown(message["content"])

        if prompt := st.chat_input("Ask a question"):
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            response = st.session_state.chatbot.get_response(prompt, st.session_state.messages) # truyền history vào 
            st.chat_message("assistant").markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            st.info("Please select a source, enter input, and click 'Load' to start chatting.")


if __name__ == "__main__":
    main()
