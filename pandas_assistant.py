
import streamlit as st
import google.generativeai as genai
import numpy as np
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
import time
import pickle

# Basit Document sınıfı
class Document:
    def __init__(self, page_content, metadata=None):
        self.page_content = page_content
        self.metadata = metadata or {}

# Vector Store
class SimpleVectorStore:
    def __init__(self, embedding_model):
        self.documents = []
        self.embeddings = []
        self.embedding_model = embedding_model
    
    def add_documents(self, documents, embeddings):
        self.documents = documents
        self.embeddings = np.array(embeddings)
    
    def similarity_search(self, query, k=3):
        if len(self.documents) == 0:
            return []
        try:
            query_embedding = self.embedding_model.encode([query])[0]
            similarities = np.dot(self.embeddings, query_embedding) / (
                np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
            )
            top_indices = np.argsort(similarities)[-k:][::-1]
            return [self.documents[i] for i in top_indices]
        except:
            return []

# RAG Sistemi
def ask_pandas_question(question, vector_store, gemini_model, k=3):
    if not vector_store or len(vector_store.documents) == 0:
        return "RAG sistemi hazır değil. Lütfen daha sonra tekrar deneyin.", 0
    
    similar_docs = vector_store.similarity_search(question, k=k)
    if not similar_docs:
        return "İlgili doküman bulunamadı.", 0
    
    context = "\\n\\n".join([doc.page_content for doc in similar_docs])
    
    prompt = f"""
    Pandas dokümantasyon asistanı olarak aşağıdaki bilgilerle soruyu cevapla:
    
    {context}
    
    Soru: {question}
    
    Cevap:
    """
    
    try:
        response = gemini_model.generate_content(prompt)
        return response.text, len(similar_docs)
    except Exception as e:
        return f"Hata: {e}", 0

# Streamlit app
def main():
    st.set_page_config(page_title="Pandas Asistanı", page_icon="🐼", layout="wide")
    
    # Session state
    if 'current_question' not in st.session_state:
        st.session_state.current_question = ""
    
    st.title("🐼 Pandas Dokümantasyon Asistanı")
    st.markdown("Pandas ile ilgili sorularınızı sorun!")
    
    # Sidebar
    st.sidebar.header("ℹ️ Sistem Durumu")
    
    # API Key
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        st.sidebar.error("❌ API anahtarı yok")
        st.error("Lütfen .env dosyasını kontrol edin.")
        return
    
    try:
        # Modeller
        genai.configure(api_key=api_key)
        gemini_model = genai.GenerativeModel('models/gemini-2.5-flash')
        embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        # RAG sistemi
        vector_store = None
        try:
            with open('rag_system.pkl', 'rb') as f:
                rag_system = pickle.load(f)
            
            vector_store = SimpleVectorStore(embedding_model)
            vector_store.add_documents(rag_system['documents'], rag_system['embeddings'])
            st.sidebar.success(f"✅ {len(rag_system['documents'])} doküman yüklendi")
        except Exception as e:
            st.sidebar.warning("⚠️ Demo modu")
            vector_store = None
        
        # Soru girişi
        question = st.text_input(
            "🔍 Pandas sorusu:", 
            value=st.session_state.current_question,
            key="question_input"
        )
        
        # Örnek sorular
        st.subheader("💡 Örnek Sorular")
        cols = st.columns(3)
        examples = [
            ("read_csv kullanımı", "read_csv nasıl kullanılır?"),
            ("DataFrame filtreleme", "DataFrame'de filtreleme nasıl yapılır?"),
            ("groupby nedir?", "groupby nedir?")
        ]
        
        for col, (text, q) in zip(cols, examples):
            with col:
                if st.button(text, use_container_width=True):
                    st.session_state.current_question = q
                    st.rerun()
        
        # Cevap
        if st.button("🚀 Cevap Al", type="primary") or question:
            if question:
                with st.spinner("Aranıyor..."):
                    answer, doc_count = ask_pandas_question(question, vector_store, gemini_model)
                    
                    st.success(f"✅ {doc_count} dokümandan cevap")
                    st.info(f"**Soru:** {question}")
                    st.markdown(f"**🤖 Cevap:** {answer}")
                    
    except Exception as e:
        st.error(f"Sistem hatası: {e}")

if __name__ == "__main__":
    main()
