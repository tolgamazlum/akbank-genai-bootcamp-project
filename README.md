# Akbank GenAI Bootcamp - Pandas RAG Asistanı

## 📋 Projenin Amacı
Pandas kütüphanesi için RAG (Retrieval Augmented Generation) tabanlı akıllı asistan uygulaması. Kullanıcıların Pandas ile ilgili sorularını, önceden işlenmiş dokümantasyon üzerinden en doğru şekilde yanıtlar.

## 🗃️ Veri Seti Hakkında Bilgi
- **Veri Seti:** poludmik/pandas_documentation
- **İçerik:** Pandas dokümantasyonu ve eğitim materyalleri
- **Kaynak:** [Hugging Face Datasets](https://huggingface.co/datasets)
- **Özellikler:** 1000+ doküman, İngilizce/Türkçe içerik

## 🛠️ Kullanılan Yöntemler
- **RAG Mimarisi:** Retrieval Augmented Generation
- **LLM Model:** Google Gemini API
- **Embedding Model:** sentence-transformers/all-MiniLM-L6-v2
- **Vektör İşleme:** Cosine Similarity + Custom Vector Store
- **Web Arayüzü:** Streamlit

## 📊 Elde Edilen Sonuçlar
- Başarılı Pandas doküman retrieval sistemi
- Kod örnekleri içeren detaylı yanıtlar
- Kullanıcı dostu web arayüzü
- Gerçek zamanlı sorgu işleme

## 🚀 Hızlı Başlangıç

### Gereksinimler
```bash
pip install -r requirements.txt