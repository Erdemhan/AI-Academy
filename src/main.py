import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import logging
import pandas as pd
import traceback
import time

from src.config import GEMINI_API_KEY, SCOPUS_API_KEY, VECTOR_DB_PATH, PDF_DOWNLOAD_DIR
from src.services.llm_service import LLMService
from src.services.scopus_service import ScopusService
from src.services.pdf_downloader import PDFDownloaderService
from src.core.query_generator import QueryGenerator
from src.core.relevance_filter import RelevanceFilter
from src.core.pdf_processor import PDFProcessor
from src.core.vector_store import VectorStoreManager
from src.functions.summarizer import StructuredSummarizer
from src.functions.synthesis import ComparativeSynthesisRAG

# Streamlit Sayfa Yapılandırması
st.set_page_config(
    page_title="AI-Academi: SLR Otomasyon Asistanı",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Logging
logger = logging.getLogger("SLR_App.UI")

# Global CSS Güzelleştirmeleri (Premium Tasarım)
st.markdown("""
<style>
    /* Font ve Genel Ayarlar */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Kart Görünümleri */
    .card {
        background-color: #f8f9fa;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #e9ecef;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.02);
        margin-bottom: 20px;
    }
    .dark .card {
        background-color: #1e222b;
        border: 1px solid #2d323f;
    }
    
    /* Vurgulu Alanlar */
    .highlight-box {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 25px;
        border-radius: 12px;
        margin-bottom: 25px;
    }
    
    /* Tablo Hizalamaları */
    .stTable {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# Singleton Servis ve Sınıf Yükleyicileri (Session State)
# ----------------------------------------------------
if "llm_service" not in st.session_state:
    st.session_state.llm_service = LLMService()
if "scopus_service" not in st.session_state:
    st.session_state.scopus_service = ScopusService()
if "pdf_downloader" not in st.session_state:
    st.session_state.pdf_downloader = PDFDownloaderService()
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStoreManager(st.session_state.llm_service)
if "query_generator" not in st.session_state:
    st.session_state.query_generator = QueryGenerator(st.session_state.llm_service)
if "relevance_filter" not in st.session_state:
    st.session_state.relevance_filter = RelevanceFilter(st.session_state.llm_service)
if "pdf_processor" not in st.session_state:
    st.session_state.pdf_processor = PDFProcessor()
if "summarizer" not in st.session_state:
    st.session_state.summarizer = StructuredSummarizer(st.session_state.llm_service)
if "synthesis_rag" not in st.session_state:
    st.session_state.synthesis_rag = ComparativeSynthesisRAG(
        st.session_state.llm_service, st.session_state.vector_store
    )

# Arama sorguları ve veri saklama state'leri
if "approved_query" not in st.session_state:
    st.session_state.approved_query = ""
if "generated_query_data" not in st.session_state:
    st.session_state.generated_query_data = None
if "scopus_results" not in st.session_state:
    st.session_state.scopus_results = []
if "scored_results" not in st.session_state:
    st.session_state.scored_results = []
if "title_scored_results" not in st.session_state:
    st.session_state.title_scored_results = []
if "abstract_scored_results" not in st.session_state:
    st.session_state.abstract_scored_results = []
if "selected_articles" not in st.session_state:
    st.session_state.selected_articles = []
if "manual_upload_needed" not in st.session_state:
    st.session_state.manual_upload_needed = {}

# İlk açılışta son oturumu otomatik yükle
if "app_initialized" not in st.session_state:
    st.session_state.app_initialized = True
    try:
        sessions = st.session_state.vector_store.get_search_sessions()
        if sessions:
            latest = sessions[-1]
            st.session_state.approved_query = latest.get("query", "")
            st.session_state.user_topic_saved = latest.get("user_topic", "")
            st.session_state.title_scored_results = latest.get("title_scored_results", [])
            st.session_state.abstract_scored_results = latest.get("abstract_scored_results", [])
            st.session_state.scopus_results = latest.get("title_scored_results", [])
            
            # Seçilen makaleleri veritabanından geri yükle
            selected = []
            if st.session_state.abstract_scored_results:
                selected = [art for art in st.session_state.abstract_scored_results if art.get("selected", False)]
            if not selected and st.session_state.title_scored_results:
                selected = [art for art in st.session_state.title_scored_results if art.get("selected", False)]
            st.session_state.selected_articles = selected
    except Exception as e:
        logger.error(f"Başlangıçta son seans yüklenirken hata: {e}")

# ----------------------------------------------------
# SIDEBAR - Durum ve Yapılandırma
# ----------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/graduation-cap.png", width=70)
    st.title("AI-Academi SLR")
    st.markdown("Systematic Literature Review (SLR) Otomasyon ve RAG Asistanı")
    
    st.divider()
    
    # Çalışma Alanı (Workspace) Yönetimi
    st.subheader("📂 Çalışma Alanı")
    
    # Mevcut koleksiyon listesini çek
    collections_list = st.session_state.vector_store.list_collections()
    active_name = st.session_state.vector_store.collection_name
    
    # Sidebar selection dropdown
    default_ws_index = 0
    if active_name in collections_list:
        default_ws_index = collections_list.index(active_name)
        
    workspace_options = collections_list + ["➕ Yeni Alan Oluştur..."]
    selected_ws = st.selectbox(
        "Aktif Çalışma Alanı:", 
        options=workspace_options, 
        index=default_ws_index if default_ws_index < len(collections_list) else 0,
        help="Farklı konular için ayrı çalışma alanları kullanarak makalelerin karışmasını önleyin."
    )
    
    if selected_ws == "➕ Yeni Alan Oluştur...":
        new_ws_name = st.text_input("Yeni Çalışma Alanı Adı:", placeholder="Örn: Blockchain Security")
        if st.button("➕ Alanı Oluştur", type="primary", use_container_width=True):
            if new_ws_name.strip():
                st.session_state.vector_store.set_active_collection(new_ws_name.strip())
                st.session_state.scopus_results = []
                st.session_state.title_scored_results = []
                st.session_state.abstract_scored_results = []
                st.session_state.selected_articles = []
                st.success(f"'{new_ws_name}' alanı oluşturuldu ve seçildi!")
                st.rerun()
            else:
                st.warning("Lütfen geçerli bir isim girin.")
    else:
        if selected_ws != active_name:
            st.session_state.vector_store.set_active_collection(selected_ws)
            # Otomatik son oturumu yükle
            try:
                sessions = st.session_state.vector_store.get_search_sessions()
                if sessions:
                    latest = sessions[-1]
                    st.session_state.approved_query = latest.get("query", "")
                    st.session_state.user_topic_saved = latest.get("user_topic", "")
                    st.session_state.title_scored_results = latest.get("title_scored_results", [])
                    st.session_state.abstract_scored_results = latest.get("abstract_scored_results", [])
                    st.session_state.scopus_results = latest.get("title_scored_results", [])
                    
                    # Seçilen makaleleri geri yükle
                    selected = []
                    if st.session_state.abstract_scored_results:
                        selected = [art for art in st.session_state.abstract_scored_results if art.get("selected", False)]
                    if not selected and st.session_state.title_scored_results:
                        selected = [art for art in st.session_state.title_scored_results if art.get("selected", False)]
                    st.session_state.selected_articles = selected
                else:
                    st.session_state.approved_query = ""
                    st.session_state.user_topic_saved = ""
                    st.session_state.scopus_results = []
                    st.session_state.title_scored_results = []
                    st.session_state.abstract_scored_results = []
                    st.session_state.selected_articles = []
            except Exception as e:
                logger.error(f"Workspace değiştirilirken son seans yükleme hatası: {e}")
                
            st.session_state.generated_query_data = None
            st.session_state.manual_upload_needed = {}
            st.rerun()
            
    # Aktif alanı silme seçeneği (eğer varsayılan değilse)
    if active_name != "Varsayılan Çalışma Alanı":
        if st.button("❌ Bu Çalışma Alanını Sil", type="secondary", use_container_width=True):
            st.session_state.vector_store.delete_collection(active_name)
            # Varsayılan çalışma alanının son oturumunu otomatik yükle
            try:
                sessions = st.session_state.vector_store.get_search_sessions()
                if sessions:
                    latest = sessions[-1]
                    st.session_state.approved_query = latest.get("query", "")
                    st.session_state.user_topic_saved = latest.get("user_topic", "")
                    st.session_state.title_scored_results = latest.get("title_scored_results", [])
                    st.session_state.abstract_scored_results = latest.get("abstract_scored_results", [])
                    st.session_state.scopus_results = latest.get("title_scored_results", [])
                else:
                    st.session_state.approved_query = ""
                    st.session_state.user_topic_saved = ""
                    st.session_state.scopus_results = []
                    st.session_state.title_scored_results = []
                    st.session_state.abstract_scored_results = []
            except Exception as e:
                logger.error(f"Workspace silinirken son seans yükleme hatası: {e}")
                
            st.session_state.generated_query_data = None
            st.session_state.manual_upload_needed = {}
            st.session_state.selected_articles = []
            st.success(f"'{active_name}' alanı silindi!")
            st.rerun()
            
    st.divider()

    # API Kontrolleri
    st.subheader("🔑 Sistem Servis Durumu")
    
    if GEMINI_API_KEY:
        st.success("Gemini API: BAĞLI")
    else:
        st.error("Gemini API Key Eksik! (.env dosyasını doldurun)")
        
    if SCOPUS_API_KEY:
        st.success("Scopus API: BAĞLI")
    else:
        st.warning("Scopus API: MOCK (Simülasyon)")

    # Dynamic Search Mode Indicator
    is_current_results_mock = False
    if st.session_state.scopus_results:
        first_doi = st.session_state.scopus_results[0].get("doi", "")
        if first_doi and first_doi.startswith("10.mock/"):
            is_current_results_mock = True

    if is_current_results_mock:
        st.warning("⚠️ **Veri Durumu: MOCK (Simüle)**\n\nAktif arama sonuçları veya yüklenen oturum sahte (simülasyon) verilerinden oluşuyor.")
    elif st.session_state.scopus_results:
        st.success("🎯 **Veri Durumu: GERÇEK**\n\nAktif arama sonuçları Elsevier API üzerinden çekilen gerçek akademik yayınlardır.")
    else:
        st.info("ℹ️ **Veri Durumu: BEKLEMEDE**\n\nArama henüz başlatılmadı.")
        
    st.divider()
    
    # Literatür Havuzu İstatistikleri
    st.subheader("📊 Literatür Havuzu")
    try:
        docs_metadata = st.session_state.vector_store.get_all_documents_metadata()
        st.metric("Kayıtlı Makale Sayısı", len(docs_metadata))
        if len(docs_metadata) > 0:
            st.info("Kayıtlı Makaleler:\n" + "\n".join([f"- {d['title'][:40]}... ({d['year']})" for d in docs_metadata[:5]]) + ("\n- ..." if len(docs_metadata) > 5 else ""))
    except Exception as e:
        st.error("Veritabanı bağlantı hatası.")
        
    st.divider()
    
    # Sıfırlama
    if st.button("🗑️ Vektör Tabanını Sıfırla", use_container_width=True):
        if st.session_state.vector_store.reset_database():
            st.success("Tüm veriler temizlendi!")
            st.rerun()
        else:
            st.error("Sıfırlama başarısız.")

# ----------------------------------------------------
# ANA EKRAN - Sekmeler (TABS)
# ----------------------------------------------------
st.markdown('<div class="highlight-box"><h1>🎓 AI-Academi SLR Otomasyon Platformu</h1><p>Akademik literatür aramalarını otomatikleştirin, alaka düzeyine göre sıralayın ve RAG tabanlı literatür matrisleri oluşturun.</p></div>', unsafe_allow_html=True)

tabs_list = [
    "🔍 1. Sorgu Oluşturucu",
    "📋 2. Makale Arama & Eleme",
    "📥 3. PDF İçe Aktarım",
    "📝 4. Makale Özetleyici",
    "📊 5. Karşılaştırmalı Sentez RAG"
]
if "active_tab" not in st.session_state:
    st.session_state.active_tab = tabs_list[0]

# Eğer önceki çalışmada kullanıcı sekmeyi manuel değiştirdiyse, aktif tabı güncelle
for k in list(st.session_state.keys()):
    if k.startswith("active_tab_widget_"):
        val = st.session_state[k]
        if val in tabs_list and val != st.session_state.active_tab:
            st.session_state.active_tab = val

def switch_tab(target_tab):
    st.session_state.active_tab = target_tab
    for k in list(st.session_state.keys()):
        if k.startswith("active_tab_widget_"):
            del st.session_state[k]

tabs = st.tabs(tabs_list, default=st.session_state.active_tab, key=f"active_tab_widget_{st.session_state.active_tab}")

# ----------------------------------------------------
# TAB 1: AKADEMİK SORGU OLUŞTURUCU (MODÜL 1)
# ----------------------------------------------------
with tabs[0]:
    st.header("🔍 Akademik Sorgu Oluşturucu")
    
    sorgu_tipi = st.radio(
        "Sorgu Hazırlama Yöntemi:",
        options=["🤖 Yapay Zeka ile Sorgu Türet", "✍️ Kendi Sorgumu Yaz"],
        horizontal=True,
        help="Arama sorgunuzu Gemini ile konunuzdan otomatik türetebilir veya kendi sorgunuzu doğrudan yazabilirsiniz."
    )
    
    st.divider()
    
    if sorgu_tipi == "🤖 Yapay Zeka ile Sorgu Türet":
        st.write("Araştırma konunuzu girin. Yapay zeka akademik eş anlamlıları ve terimleri türeterek Scopus için dengeli bir arama sorgusu hazırlayacaktır.")
        user_topic = st.text_input(
            "Araştırma Konunuz:", 
            value=st.session_state.get("user_topic_saved", ""),
            placeholder="Örn: UAV-IoT data collection security and cryptography"
        )
        
        if st.button("🚀 Akademik Sorgu Türet", type="secondary", use_container_width=True):
            if not user_topic:
                st.warning("Lütfen bir konu giriniz.")
            else:
                with st.spinner("LLM terimleri türetiyor ve sorguyu hazırlıyor..."):
                    try:
                        query_data = st.session_state.query_generator.generate_scopus_query(user_topic)
                        st.session_state.generated_query_data = query_data
                        st.session_state.user_topic_saved = user_topic
                        st.success("Sorgu başarıyla türetildi!")
                    except Exception as e:
                        st.error(f"Sorgu türetilen hata oluştu: {e}")
                        st.code(traceback.format_exc())
                        
        if st.session_state.generated_query_data is not None:
            # Sonuçları göster
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📚 Türetilen Akademik Terimler")
                st.write("**Eş Anlamlılar:**", ", ".join(st.session_state.generated_query_data.synonyms))
                st.write("**Teknik Terimler:**", ", ".join(st.session_state.generated_query_data.technical_terms))
                st.write("**Kısaltmalar:**", ", ".join(st.session_state.generated_query_data.acronyms) if st.session_state.generated_query_data.acronyms else "Yok")
                st.write("**Alt Alanlar:**", ", ".join(st.session_state.generated_query_data.sub_branches))
                
            with col2:
                st.subheader("🎯 Önerilen Scopus Sorgusu")
                st.info("Bu sorguyu düzenleyebilir ve onaylayabilirsiniz:")
                approved_query = st.text_area(
                    "Scopus Arama Stringi:", 
                    value=st.session_state.generated_query_data.proposed_scopus_query, 
                    height=120,
                    key="llm_query_textarea"
                )
                
                if st.button("🎯 Sorguyu Onayla ve Arama Sekmesine Gönder", type="primary", use_container_width=True, key="btn_confirm_llm"):
                    st.session_state.approved_query = approved_query
                    st.session_state.scopus_results = []
                    st.session_state.title_scored_results = []
                    st.session_state.abstract_scored_results = []
                    switch_tab("📋 2. Makale Arama & Eleme")
                    st.toast("Arama sorgusu onaylandı ve yönlendiriliyorsunuz...")
                    st.rerun()
                    
    else:  # Kendi Sorgumu Yaz
        st.write("Kendi hazırladığınız Scopus uyumlu arama sorgusunu girerek doğrudan arama aşamasına geçebilirsiniz.")
        
        manual_topic = st.text_input(
            "Araştırma Konusu Başlığı (Çalışma alanı ve özetler için):",
            value=st.session_state.get("user_topic_saved", "UAV-IoT Jamming Security"),
            placeholder="Örn: UAV-IoT Jamming Security"
        )
        
        manual_query = st.text_area(
            "Scopus Arama Stringi (Kendi Sorgunuz):",
            value=st.session_state.get("approved_query", 'TITLE-ABS-KEY(("UAV" OR "drone") AND ("IoT" OR "Internet of Things") AND ("jammer" OR "jamming") AND "security")'),
            height=150,
            placeholder='Örn: TITLE-ABS-KEY(("UAV" OR "drone") AND ("IoT" OR "Internet of Things") AND "security")'
        )
        
        if st.button("🎯 Sorguyu Onayla ve Arama Sekmesine Gönder", type="primary", use_container_width=True, key="btn_confirm_manual"):
            if not manual_topic.strip():
                st.warning("Lütfen bir araştırma konusu başlığı girin.")
            elif not manual_query.strip():
                st.warning("Lütfen geçerli bir arama sorgusu girin.")
            else:
                st.session_state.approved_query = manual_query
                st.session_state.user_topic_saved = manual_topic
                st.session_state.scopus_results = []
                st.session_state.title_scored_results = []
                st.session_state.abstract_scored_results = []
                switch_tab("📋 2. Makale Arama & Eleme")
                st.toast("Kendi sorgunuz onaylandı ve yönlendiriliyorsunuz...")
                st.rerun()

# ----------------------------------------------------
# TAB 2: SCOPUS ARAMA VE ELEME (MODÜL 2)
# ----------------------------------------------------
with tabs[1]:
    st.header("📋 Makale Arama ve Abstract Eleme")
    
    # Geçmiş arama oturumlarını yükle
    sessions = st.session_state.vector_store.get_search_sessions()
    session_options = ["➕ Yeni Arama Başlat..."] + [s["query"] for s in sessions]
    
    # Eğer aktif sorgu session_options içinde varsa, varsayılan olarak onu seç
    default_session_index = 0
    if st.session_state.approved_query in session_options:
        default_session_index = session_options.index(st.session_state.approved_query)
        
    query_key_part = st.session_state.approved_query[:50].replace(" ", "_").replace("\"", "_").replace("'", "_")
    selected_session = st.selectbox(
        "🔍 Arama Geçmişi:",
        options=session_options,
        index=default_session_index,
        key=f"selectbox_history_{st.session_state.vector_store.collection_name}_{query_key_part}",
        help="Geçmişte bu çalışma alanında yaptığınız aramaları ve puanlamaları geri yükleyin."
    )
    
    # Geçmiş arama seçildiyse veya değiştirildiyse state'leri güncelle
    if selected_session != "➕ Yeni Arama Başlat...":
        session_data = next((s for s in sessions if s["query"] == selected_session), None)
        if session_data:
            st.session_state.approved_query = session_data["query"]
            st.session_state.user_topic_saved = session_data["user_topic"]
            st.session_state.title_scored_results = session_data["title_scored_results"]
            st.session_state.abstract_scored_results = session_data["abstract_scored_results"]
            st.session_state.scopus_results = session_data["title_scored_results"]
            
            # Seçilen makaleleri geri yükle
            selected = []
            if st.session_state.abstract_scored_results:
                selected = [art for art in st.session_state.abstract_scored_results if art.get("selected", False)]
            if not selected and st.session_state.title_scored_results:
                selected = [art for art in st.session_state.title_scored_results if art.get("selected", False)]
            st.session_state.selected_articles = selected
    else:
        # Eğer kullanıcı bilerek dropdown'dan "Yeni Arama Başlat"ı seçtiyse ve aktif sorgu geçmişten yüklenmiş bir sorguysa sıfırla
        is_active_query_in_history = any(s["query"] == st.session_state.approved_query for s in sessions)
        if is_active_query_in_history:
            st.session_state.approved_query = ""
            st.session_state.title_scored_results = []
            st.session_state.abstract_scored_results = []
            st.session_state.scopus_results = []
            
    if not st.session_state.approved_query and selected_session == "➕ Yeni Arama Başlat...":
        st.info("Lütfen önce 1. Sekmede bir arama sorgusu oluşturun veya aşağıya manuel bir sorgu yapıştırın.")
        manual_query = st.text_area("Manuel Scopus Sorgusu Yapıştırın:", value='TITLE-ABS-KEY("UAV-IoT" AND "security" AND "cryptography")')
        if st.button("Sorguyu Manuel Onayla"):
            st.session_state.approved_query = manual_query
            st.session_state.user_topic_saved = "UAV-IoT data collection security"
            st.success("Sorgu kaydedildi!")
            st.rerun()
    else:
        if selected_session == "➕ Yeni Arama Başlat...":
            st.write(f"**Aktif Arama Sorgusu:** `{st.session_state.approved_query}`")
            search_count = st.slider("Çekilecek Makale Sayısı (Maks):", min_value=10, max_value=300, value=100, step=10)
            
            if st.button("🌐 Scopus Arama & Başlık Analizi Başlat", type="primary"):
                with st.spinner("Scopus taranıyor ve başlıklar analiz ediliyor..."):
                    try:
                        # 1. Scopus'tan makaleleri çek
                        raw_articles = st.session_state.scopus_service.search_articles(
                            st.session_state.approved_query, count=search_count
                        )
                        
                        if not raw_articles:
                            st.error("Scopus araması sonucu bulunamadı.")
                        else:
                            st.session_state.scopus_results = raw_articles
                            
                            # 2. LLM Başlık Alaka puanlaması yap
                            scored = st.session_state.relevance_filter.filter_by_titles(
                                st.session_state.user_topic_saved, raw_articles
                            )
                            # Varsayılan seçim değerini ata
                            for art in scored:
                                art["selected"] = art.get("relevance_score", 0) >= 65
                                
                            st.session_state.title_scored_results = scored
                            st.session_state.abstract_scored_results = []
                            
                            # Oturumu veri tabanına kaydet
                            st.session_state.vector_store.save_search_session(
                                query=st.session_state.approved_query,
                                user_topic=st.session_state.user_topic_saved,
                                title_scored_results=scored,
                                abstract_scored_results=[]
                            )
                            
                            # No longer need manual session state key assignment thanks to dynamic selectbox key
                            
                            st.success("Arama ve başlık alaka analizi tamamlandı! Oturum çalışma alanına kaydedildi.")
                            st.rerun()
                    except Exception as e:
                        st.error(f"Hata oluştu: {e}")
                        st.code(traceback.format_exc())
        else:
            st.info(f"📁 **Geçmiş Oturum Yüklendi** | Sorgu: `{st.session_state.approved_query}` | Konu: `{st.session_state.user_topic_saved}`")
            if st.button("🗑️ Bu Arama Geçmişini Çalışma Alanından Sil", type="secondary"):
                st.session_state.vector_store.delete_search_session(selected_session)
                st.session_state.approved_query = ""
                st.session_state.title_scored_results = []
                st.session_state.abstract_scored_results = []
                st.session_state.selected_articles = []
                
                # No longer need manual session state key assignment thanks to dynamic selectbox key
                
                st.success("Arama oturumu silindi!")
                st.rerun()

        # Puanlanmış sonuçları listele (st.data_editor ile)
        if st.session_state.title_scored_results:
            # --- ARAMA İSTATİSTİKLERİ VE GRAFİK ---
            st.subheader("📊 Arama ve Literatür İstatistikleri")
            
            # Yıl verilerini çıkarıp grupla
            years_list = [art.get("year", "Bilinmeyen") for art in st.session_state.scopus_results]
            df_years = pd.DataFrame({"Yıl": years_list})
            df_years_grouped = df_years.groupby("Yıl").size().reset_index(name="Makale Sayısı")
            df_years_grouped = df_years_grouped.sort_values(by="Yıl")
            
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("Toplam Bulunan Makale", len(st.session_state.scopus_results))
            with col_m2:
                if not df_years_grouped.empty:
                    oldest_year = df_years_grouped["Yıl"].min()
                    newest_year = df_years_grouped["Yıl"].max()
                    st.metric("Zaman Aralığı", f"{oldest_year} - {newest_year}")
                else:
                    st.metric("Zaman Aralığı", "Belirsiz")
            with col_m3:
                if not df_years_grouped.empty:
                    idx_max = df_years_grouped["Makale Sayısı"].idxmax()
                    peak_year = df_years_grouped.loc[idx_max]["Yıl"]
                    peak_count = df_years_grouped.loc[idx_max]["Makale Sayısı"]
                    st.metric("En Yoğun Yıl (Yayın)", f"{peak_year} ({peak_count} Makale)")
                else:
                    st.metric("En Yoğun Yıl (Yayın)", "Belirsiz")
                    
            # Sütun grafiği çizdir
            st.write("**Yıl Bazlı Yayın Dağılımı:** *(Sütunların üzerine gelerek o yıla ait makale sayılarını görebilirsiniz)*")
            st.bar_chart(
                df_years_grouped,
                x="Yıl",
                y="Makale Sayısı",
                color="#1e3c72",
                use_container_width=True
            )
            
            st.divider()
            
            st.subheader("📋 1. Aşama: Başlık Alaka Puanına Göre Sıralı Makaleler")
            st.write("Değerlendirilecek makaleleri seçin. Alaka düzeyi %65 ve üzeri olanlar otomatik seçilmiştir:")
            
            # DataFrame oluştur (Yazarlar ve DOI alanları kaldırıldı, kayıtlı seçimler yüklendi)
            df_data = []
            for art in st.session_state.title_scored_results:
                score = art.get("relevance_score", 0)
                is_checked = art.get("selected", score >= 65)
                df_data.append({
                    "Seç": is_checked,
                    "Başlık": art.get("title", "No Title"),
                    "Alaka Puanı": score,
                    "Akademik Gerekçe": art.get("relevance_reasoning", "Açıklama yok."),
                    "Yıl": art.get("year", "Unknown")
                })
            
            df = pd.DataFrame(df_data)
            
            # Veri tablosunu st.data_editor ile göster
            edited_df = st.data_editor(
                df,
                column_config={
                    "Seç": st.column_config.CheckboxColumn(
                        "Seç",
                        help="Abstract analizi yapılacak veya içe aktarılacak makaleleri seçin",
                        default=False,
                    ),
                    "Başlık": st.column_config.TextColumn("Başlık", width="medium"),
                    "Alaka Puanı": st.column_config.NumberColumn(
                        "Alaka Puanı",
                        help="LLM tarafından verilen başlık alaka puanı",
                        format="%d%%",
                        width="small"
                    ),
                    "Akademik Gerekçe": st.column_config.TextColumn("Akademik Gerekçe", width="large"),
                    "Yıl": st.column_config.TextColumn("Yıl", width="small")
                },
                disabled=["Başlık", "Alaka Puanı", "Akademik Gerekçe", "Yıl"],
                hide_index=True,
                use_container_width=True,
                key=f"article_editor_{st.session_state.vector_store.collection_name}_{st.session_state.approved_query[:30]}"
            )
            
            # Gerekçe detaylarını gösterme (çoklu satır okumak için)
            selected_rows = edited_df[edited_df["Seç"] == True]
            if not selected_rows.empty:
                with st.expander("🔍 Seçilen Makalelerin Akademik Gerekçeleri (Başlık Bazlı)", expanded=True):
                    for idx, row in selected_rows.iterrows():
                        st.markdown(f"**📄 {row['Başlık']} ({row['Yıl']})**")
                        st.info(f"**Gerekçe:** {row['Akademik Gerekçe']}")
            
            # Seçilen makale sayısı ve indeksleri
            selected_indexes = edited_df[edited_df["Seç"] == True].index.tolist()
            st.metric("Seçilen Makale Sayısı (Başlık Sonrası)", len(selected_indexes))
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔍 Seçilenlerin Abstract Analizini Başlat (2. Aşama)", type="secondary", use_container_width=True):
                    # Seçim durumlarını listeye kaydet ve veri tabanını güncelle
                    for idx, row in edited_df.iterrows():
                        st.session_state.title_scored_results[idx]["selected"] = bool(row["Seç"])
                        
                    selected_sub_articles = [st.session_state.title_scored_results[idx] for idx in selected_indexes]
                    if not selected_sub_articles:
                        st.warning("Lütfen önce listeden en az bir makale seçin.")
                    else:
                        with st.spinner("Seçilen makalelerin abstract'ları analiz ediliyor (1-2 istekte)..."):
                            try:
                                abstract_scored = st.session_state.relevance_filter.filter_by_abstracts(
                                    st.session_state.user_topic_saved, selected_sub_articles
                                )
                                # Varsayılan seçim değerlerini ata
                                for art in abstract_scored:
                                    art["selected"] = art.get("relevance_score", 0) >= 70
                                    
                                st.session_state.abstract_scored_results = abstract_scored
                                
                                # Oturumu veri tabanına kaydet
                                st.session_state.vector_store.save_search_session(
                                    query=st.session_state.approved_query,
                                    user_topic=st.session_state.user_topic_saved,
                                    title_scored_results=st.session_state.title_scored_results,
                                    abstract_scored_results=abstract_scored
                                )
                                st.success("Abstract analizi başarıyla tamamlandı! Arama oturumu güncellendi.")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Hata oluştu: {e}")
                                
            with col2:
                if st.button("📥 Seçilen Makaleleri Doğrudan İçe Aktar", type="primary", use_container_width=True):
                    # Seçimleri kaydet
                    for idx, row in edited_df.iterrows():
                        st.session_state.title_scored_results[idx]["selected"] = bool(row["Seç"])
                        
                    st.session_state.vector_store.save_search_session(
                        query=st.session_state.approved_query,
                        user_topic=st.session_state.user_topic_saved,
                        title_scored_results=st.session_state.title_scored_results,
                        abstract_scored_results=st.session_state.abstract_scored_results
                    )
                    
                    selected_articles = [st.session_state.title_scored_results[idx] for idx in selected_indexes]
                    st.session_state.selected_articles = selected_articles
                    switch_tab("📥 3. PDF İçe Aktarım")
                    st.success(f"{len(selected_articles)} adet makale indirme listesine eklendi. Yönlendiriliyorsunuz...")
                    st.rerun()
            
            # 2. Aşama (Abstract analiz sonuçları) tablosu
            if st.session_state.abstract_scored_results:
                st.divider()
                st.subheader("🎯 2. Aşama: Abstract Alaka Puanına Göre Seçilen Makaleler")
                st.write("Abstract analiz sonuçlarını inceleyin. Alaka düzeyi %70 ve üzeri olanlar otomatik seçilmiştir:")
                
                df2_data = []
                for art in st.session_state.abstract_scored_results:
                    score = art.get("relevance_score", 0)
                    is_checked2 = art.get("selected", score >= 70)
                    df2_data.append({
                        "Seç": is_checked2,
                        "Başlık": art.get("title", "No Title"),
                        "Alaka Puanı": score,
                        "Akademik Gerekçe": art.get("relevance_reasoning", "Açıklama yok."),
                        "Yıl": art.get("year", "Unknown")
                    })
                
                df2 = pd.DataFrame(df2_data)
                
                edited_df2 = st.data_editor(
                    df2,
                    column_config={
                        "Seç": st.column_config.CheckboxColumn(
                            "Seç",
                            help="Literatür havuzuna eklenecek makaleleri seçin",
                            default=False,
                        ),
                        "Başlık": st.column_config.TextColumn("Başlık", width="medium"),
                        "Alaka Puanı": st.column_config.NumberColumn(
                            "Alaka Puanı",
                            help="LLM tarafından verilen abstract alaka puanı",
                            format="%d%%",
                            width="small"
                        ),
                        "Akademik Gerekçe": st.column_config.TextColumn("Akademik Gerekçe", width="large"),
                        "Yıl": st.column_config.TextColumn("Yıl", width="small")
                    },
                    disabled=["Başlık", "Alaka Puanı", "Akademik Gerekçe", "Yıl"],
                    hide_index=True,
                    use_container_width=True,
                    key=f"abstract_editor_{st.session_state.vector_store.collection_name}_{st.session_state.approved_query[:30]}"
                )
                
                # Gerekçe detaylarını gösterme (çoklu satır okumak için)
                selected_rows2 = edited_df2[edited_df2["Seç"] == True]
                if not selected_rows2.empty:
                    with st.expander("🔍 Seçilen Makalelerin Akademik Gerekçeleri (Abstract Bazlı)", expanded=True):
                        for idx, row in selected_rows2.iterrows():
                            st.markdown(f"**📄 {row['Başlık']} ({row['Yıl']})**")
                            st.info(f"**Gerekçe:** {row['Akademik Gerekçe']}")
                
                selected_indexes2 = edited_df2[edited_df2["Seç"] == True].index.tolist()
                st.metric("Nihai Seçilen Makale Sayısı (Abstract Sonrası)", len(selected_indexes2))
                
                if st.button("📥 Abstract Analizi Yapılan Makaleleri İçe Aktar", type="primary", use_container_width=True):
                    # Seçimleri güncelle
                    for idx, row in edited_df2.iterrows():
                        st.session_state.abstract_scored_results[idx]["selected"] = bool(row["Seç"])
                        
                    st.session_state.vector_store.save_search_session(
                        query=st.session_state.approved_query,
                        user_topic=st.session_state.user_topic_saved,
                        title_scored_results=st.session_state.title_scored_results,
                        abstract_scored_results=st.session_state.abstract_scored_results
                    )
                    
                    selected_articles = [st.session_state.abstract_scored_results[idx] for idx in selected_indexes2]
                    st.session_state.selected_articles = selected_articles
                    switch_tab("📥 3. PDF İçe Aktarım")
                    st.success(f"{len(selected_articles)} adet makale nihai indirme listesine eklendi. Yönlendiriliyorsunuz...")
                    st.rerun()

# ----------------------------------------------------
# TAB 3: PDF İNDİRME VE VEKTÖRLEŞTİRME (MODÜL 3)
# ----------------------------------------------------
with tabs[2]:
    st.header("📥 PDF İçe Aktarım ve Vektörleştirme")
    
    # Google NotebookLM Entegrasyon Yardımcısı (Kolay erişim için en üste alındı)
    st.subheader("🧠 Google NotebookLM Entegrasyon Yardımcısı")
    st.write("İndirdiğiniz PDF dosyalarını Google NotebookLM'e hızlıca yüklemek için aşağıdaki adımları takip edebilirsiniz:")
    
    col_n1, col_n2 = st.columns(2)
    with col_n1:
        active_ws = st.session_state.vector_store.collection_name
        workspace_dir = Path(PDF_DOWNLOAD_DIR) / active_ws
        
        if st.button("📂 Belgeleri Klasörde Göster (Windows Gezgini)", use_container_width=True):
            # Klasörün varlığından emin ol
            workspace_dir.mkdir(parents=True, exist_ok=True)
            
            # Eski kök dizindeki PDF'leri bu workspace'in klasörüne otomatik taşı (Geriye dönük uyumluluk)
            if "selected_articles" in st.session_state:
                import shutil
                for art in st.session_state.selected_articles:
                    doi = art.get("doi", "")
                    if doi:
                        doi_safe = doi.replace("/", "_").replace("\\", "_").replace(":", "_")
                        root_pdf = Path(PDF_DOWNLOAD_DIR) / f"{doi_safe}.pdf"
                        if root_pdf.exists() and not (workspace_dir / f"{doi_safe}.pdf").exists():
                            try:
                                shutil.move(root_pdf, workspace_dir / f"{doi_safe}.pdf")
                            except Exception:
                                pass
                                
            # Klasörü Windows Gezgini'nde aç
            import os
            try:
                os.startfile(str(workspace_dir.resolve()))
                st.toast("Klasör açıldı!")
            except Exception as folder_err:
                st.error(f"Klasör açılamadı: {folder_err}")
                
    with col_n2:
        st.markdown(
            '<a href="https://notebooklm.google.com/" target="_blank" style="text-decoration:none;">'
            '<button style="width:100%; height:38px; border-radius:4px; background-color:#1e3c72; color:white; border:none; cursor:pointer; font-weight:bold;">'
            '🌐 Google NotebookLM\'i Aç'
            '</button></a>',
            unsafe_allow_html=True
        )
    
    st.info("💡 **Nasıl Kullanılır?** Yukarıdaki butonla Google NotebookLM'i açın, yeni bir not defteri oluşturun ve açılan klasördeki PDF dosyalarını doğrudan tarayıcınıza sürükleyip kaynak olarak ekleyin.")
    
    st.divider()
    
    if not st.session_state.selected_articles:
        st.info("Lütfen önce 'Makale Arama & Eleme' sekmesinden indirilecek makaleleri seçin.")
    else:
        st.write("Seçilen makalelerin tam metinlerini veritabanına ekleyin. Otomatik tarayıcı indiricisini çalıştırabilir veya yayıncı sayfalarından manuel indirip sisteme yükleyebilirsiniz.")
        
        # Vektör veri tabanındaki mevcut DOI'leri çek
        try:
            registered_dois = st.session_state.vector_store.get_all_document_dois()
        except Exception:
            registered_dois = []
            
        to_process = st.session_state.selected_articles
        
        # 1. Yöntem: Otomatik Tarayıcı İndirme İstasyonu (Yeni/Önerilen)
        st.subheader("⚡ 1. Yöntem: Otomatik Tarayıcı ile PDF İndir ve Yükle")
        st.markdown("""
        Bu araç, makalelerin yayıncı sitelerine otomatik olarak gider ve PDF indirme butonlarını tetikler.
        - **Açık Erişimli (Open Access)** makaleler doğrudan indirilir.
        - **Abonelik Gerektiren** makalelerin inebilmesi için bilgisayarınızın kütüphane/kurum ağına (veya VPN) bağlı olması gerekir.
        """)
        
        col_c1, col_c2 = st.columns([3, 5])
        with col_c1:
            headless_mode = st.checkbox(
                "🤖 Tarayıcıyı Arka Planda Çalıştır (Headless Mode)", 
                value=True,
                help="İşaretlenirse tarayıcı penceresi gizli çalışır. İşaret kaldırılırsa tarayıcının indirme adımlarını görebilirsiniz."
            )
            
        with col_c2:
            start_auto_download = st.button("⚡ Seçilenleri Otomatik İndirmeyi Başlat", type="primary", use_container_width=True)
            
        if start_auto_download:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            success_count = 0
            fail_count = 0
            
            # Otomatik indirme başlat
            for idx, art in enumerate(to_process):
                title = art["title"]
                doi = art["doi"]
                
                # Zaten kayıtlıysa atla
                if doi in registered_dois:
                    success_count += 1
                    progress_bar.progress((idx + 1) / len(to_process))
                    continue
                    
                status_text.markdown(f"[{idx+1}/{len(to_process)}] İndiriliyor ve Vektörleştiriliyor: **{title}**")
                
                try:
                    # PDF indirmeyi dene (Unpaywall + Selenium fallback)
                    pdf_path = st.session_state.pdf_downloader.download_paper(
                        doi=doi, 
                        title=title, 
                        headless=headless_mode,
                        workspace_name=st.session_state.vector_store.collection_name
                    )
                    
                    if pdf_path:
                        # PDF'ten metin çıkar
                        extracted_text = st.session_state.pdf_processor.extract_text_from_pdf(pdf_path)
                        if extracted_text:
                            # Parçala ve veritabanına ekle
                            chunks = st.session_state.pdf_processor.chunk_text(extracted_text, art)
                            success = st.session_state.vector_store.add_chunks(chunks)
                            if success:
                                success_count += 1
                                st.toast(f"✅ Başarıyla eklendi: {title[:30]}")
                            else:
                                fail_count += 1
                                logger.error(f"Vektörleştirme hatası: {title}")
                        else:
                            fail_count += 1
                            logger.error(f"Metin ayıklanamadı: {pdf_path}")
                    else:
                        fail_count += 1
                        logger.warning(f"PDF indirilemedi: {title}")
                except Exception as auto_err:
                    fail_count += 1
                    logger.error(f"Otomatik indirme sırasında hata: {auto_err}")
                    
                progress_bar.progress((idx + 1) / len(to_process))
                time.sleep(0.5)
                
            # Tarayıcıyı kapat ve temizle
            st.session_state.pdf_downloader.close()
            
            status_text.empty()
            st.success(f"Otomatik indirme işlemi tamamlandı! Başarılı: {success_count}, Başarısız: {fail_count}")
            st.rerun()
            
        st.divider()
        
        # 2. Aşama: Manuel Yükleme İstasyonu (Yedek)
        st.subheader("✍️ 2. Yöntem: Tekli Manuel PDF Yükleme İstasyonu (Yedek)")
        st.markdown("Otomatik indirme başarısız olursa, makaleyi yayıncı sayfasından manuel indirip buraya yükleyebilirsiniz:")
        st.divider()
        
        for idx, art in enumerate(to_process):
            title = art["title"]
            doi = art["doi"]
            authors = art["authors"]
            year = art["year"]
            
            # DOI tabanlı yayıncı bağlantısı
            publisher_url = f"https://doi.org/{doi}" if doi else f"https://scholar.google.com/scholar?q={title}"
            
            # Kart tasarımı
            is_registered = doi in registered_dois
            
            # Sütun tasarımı: Açıklama, Durum, Yükleme
            col_desc, col_status, col_upload = st.columns([5, 2, 3])
            
            with col_desc:
                st.markdown(f"**{idx+1}. {title}** ({year})")
                st.markdown(f"*{authors}*")
                st.markdown(f"[🌐 Makaleyi Yayıncıda Aç (DOI)]({publisher_url}) | DOI: `{doi}`")
                
            with col_status:
                if is_registered:
                    st.success("🟢 Kayıtlı")
                else:
                    st.warning("🔴 PDF Bekleniyor")
                    
            with col_upload:
                upload_label = "Yükle / Güncelle" if is_registered else "PDF Dosyası Sürükleyin"
                uploaded_file = st.file_uploader(upload_label, type=["pdf"], key=f"manual_upload_{doi.replace('/', '_')}_{idx}", label_visibility="collapsed")
                
                if uploaded_file is not None:
                    with st.spinner("PDF ayrıştırılıyor ve vektörleştiriliyor..."):
                        try:
                            # PDF'i yerel download dizininde workspace klasörüne kaydet
                            active_ws = st.session_state.vector_store.collection_name
                            workspace_dir = Path(PDF_DOWNLOAD_DIR) / active_ws
                            workspace_dir.mkdir(parents=True, exist_ok=True)
                            save_path = workspace_dir / f"{doi.replace('/', '_')}.pdf"
                            with open(save_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                                
                            # fitz (PyMuPDF) ile çift sütun korumalı ayıkla
                            extracted_text = st.session_state.pdf_processor.extract_text_from_pdf(str(save_path))
                            
                            # Chunk'la ve vektör veri tabanına ekle
                            chunks = st.session_state.pdf_processor.chunk_text(extracted_text, art)
                            success = st.session_state.vector_store.add_chunks(chunks)
                            
                            if success:
                                st.success("✅ Vektörleştirildi!")
                                st.toast(f"✅ Eklendi: {title[:30]}")
                                st.rerun()
                        except Exception as e:
                            st.error(f"Yükleme hatası: {e}")
            st.markdown("---")
            
        # 3. Yöntem: Elsevier API ile Otomatik Metin Çekme (Deneysel)
        with st.expander("⚡ 3. Yöntem: Elsevier API ile Otomatik Metin Çekmeyi Dene (Deneysel / Elsevier Kurumsal Erişim Gerektirir)"):
            st.write("Elsevier Scopus Full-Text API üzerinden Elsevier yayınlarının (ScienceDirect) tam metinlerini çekmeyi dener. VPN veya kurumsal ağ gerektirir.")
            if st.button("⚡ Elsevier API ile İndirme Sürecini Başlat", type="secondary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                success_count = 0
                fail_count = 0
                
                for idx, art in enumerate(to_process):
                    title = art["title"]
                    doi = art["doi"]
                    
                    status_text.write(f"[{idx+1}/{len(to_process)}] API üzerinden indiriliyor: **{title}**")
                    
                    # PDF İndirmeyi dene
                    text_content = st.session_state.scopus_service.download_fulltext_text(doi)
                    
                    if text_content:
                        chunks = st.session_state.pdf_processor.chunk_text(text_content, art)
                        success = st.session_state.vector_store.add_chunks(chunks)
                        if success:
                            success_count += 1
                            st.toast(f"✅ Eklendi: {title[:30]}")
                        else:
                            fail_count += 1
                    else:
                        fail_count += 1
                        
                    progress_bar.progress((idx + 1) / len(to_process))
                    
                status_text.empty()
                st.success(f"API işlem tamamlandı! Başarılı: {success_count}, Başarısız: {fail_count}")
                st.rerun()
                


# ----------------------------------------------------
# TAB 4: MAKALE ÖZETLEYİCİ (FONKSİYON 1)
# ----------------------------------------------------
with tabs[3]:
    st.header("📝 Yapılandırılmış Standart Format Özetleyici")
    st.write("Veritabanında kayıtlı makalelerden birini seçerek, katı akademik şablona uygun analiz çıktısını üretebilirsiniz.")
    
    # Veritabanındaki kayıtlı makale listesini al
    try:
        registered_docs = st.session_state.vector_store.get_all_documents_metadata()
    except Exception:
        registered_docs = []
        
    if not registered_docs:
        st.info("Kayıtlı makale bulunamadı. Lütfen önce makale tarayın ve içe aktarın.")
    else:
        # Arayüzde makale başlığı ve yılını gösterip, arka planda DOI'yi alıyoruz
        options = {f"{doc['title']} ({doc['year']})": doc['doi'] for doc in registered_docs}
        selected_title = st.selectbox("Analiz Edilecek Makaleyi Seçin:", list(options.keys()))
        selected_doi = options[selected_title]
        
        # Varsayılan Akademik Şablon
        default_template = """- MAKALE ADI VE YAZARLARI:
- ÇALIŞMANIN TEMEL AMACI:
- ELE ALINAN TEHDİT MODELİ (Detaylı):
- ÖNERİLEN GÜVENLİK MEKANİZMASI / ÇÖZÜM:
- METODOLOJİ VE TEST DÜZENİ:
- BULGULAR VE ELDE EDİLEN SONUÇLAR:
- TESPİT EDİLEN LİTERATÜR BOŞLUKLARI (Research Gaps):"""
        
        custom_template = st.text_area("Dikte Edilecek Akademik Şablon Formatı:", value=default_template, height=180)
        
        if st.button("📝 Yapılandırılmış Analiz Raporu Üret", type="primary"):
            with st.spinner("Detaylı akademik analiz yapılıyor..."):
                try:
                    # ChromaDB'den bu DOI'ye ait tüm chunk'ları çek
                    collection = st.session_state.vector_store.collection
                    # chroma `get` metodu ile metadata bazlı filtreleme
                    results = collection.get(where={"doi": selected_doi})
                    
                    chunks = results.get("documents", [])
                    
                    if not chunks:
                        st.error("Bu makaleye ait metin parçaları veritabanında bulunamadı.")
                    else:
                        active_ws = st.session_state.vector_store.collection_name
                        summary = st.session_state.summarizer.summarize_article(chunks, custom_template, selected_doi, active_ws)
                        
                        st.subheader("🎯 Akademik Özet ve Analiz Çıktısı")
                        st.markdown(summary)
                        
                        # İndirme Butonu
                        st.download_button(
                            label="📥 Analiz Çıktısını İndir (.md)",
                            data=summary,
                            file_name=f"makale_analiz_{selected_doi.replace('/', '_')}.md",
                            mime="text/markdown"
                        )
                except Exception as e:
                    st.error(f"Özet üretme hatası: {e}")
                    st.code(traceback.format_exc())

# ----------------------------------------------------
# TAB 5: KARŞILAŞTIRMALI SENTEZ RAG (FONKSİYON 2)
# ----------------------------------------------------
with tabs[4]:
    st.header("📊 Karşılaştırmalı Literatür Sentezi (SLR RAG)")
    st.write("Veritabanındaki tüm makaleler üzerinde akıllı bir RAG mekanizması çalıştırın. Analitik sorularınız için sentez raporu ve kırılmaz karşılaştırmalı matris tablosu üretilecektir.")
    
    default_query = "UAV-IoT veri toplama alanında, gerçekten tehdit modeli ve güvenlik önlemi içeren çalışmaların senaryoları nelerdir?"
    user_query = st.text_area("Araştırma Sorunuz / Analitik Sorgu:", value=default_query, height=80)
    
    k_chunks = st.slider("Analiz Edilecek En Yakın Metin Parçası Sayısı (k):", min_value=5, max_value=40, value=20)
    
    if st.button("📊 Karşılaştırmalı Sentez Matrisini Oluştur", type="primary"):
        with st.spinner("Tüm dökümanlar taranıyor, çapraz sentez yapılıyor ve matris tablosu hizalanıyor..."):
            try:
                synthesis_result = st.session_state.synthesis_rag.generate_synthesis(user_query, k=k_chunks)
                
                st.subheader("🎯 Sentezlenen SLR Raporu ve Karşılaştırmalı Matris")
                st.markdown(synthesis_result)
                
                # İndirme Butonu
                st.download_button(
                    label="📥 Sentez ve Matrisi İndir (.md)",
                    data=synthesis_result,
                    file_name="slr_karsilastirmali_sentez_matrisi.md",
                    mime="text/markdown"
                )
            except Exception as e:
                st.error(f"Sentez oluşturma hatası: {e}")
                st.code(traceback.format_exc())
