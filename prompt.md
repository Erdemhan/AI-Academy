# SLR Otomasyon Sistemi: Sistem Mimari ve Tasarım Belgesi

Bu döküman, Systematic Literature Review (SLR) süreçlerini otomatize etmek amacıyla geliştirilecek Python tabanlı uygulamanın yazılımsal gereksinimlerini, veri şemalarını, hata yönetim protokollerini ve geliştirme yönergelerini tanımlar.

---

## 1. Genel Mimari ve Klasör Yapısı

Sistem, SOLID prensiplerine uygun, katmanlı bir modüler mimari ile tasarlanmıştır.

```text
aiacademi/
├── .env                  # API anahtarları ve yerel yapılandırma
├── requirements.txt      # Python kütüphane bağımlılıkları
├── prompt.md             # Sistem Tasarım Belgesi (Bu dosya)
├── src/
│   ├── __init__.py
│   ├── config.py         # Ayarlar ve Logging yapılandırması
│   ├── main.py           # Streamlit Arayüzü (Modül 4 - Uygulama Giriş Noktası)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── llm_service.py   # Gemini API ve Yapılandırılmış Çıktı Yönetimi
│   │   └── scopus_service.py# Scopus Search ve Full-Text API İstemcisi
│   ├── core/
│   │   ├── __init__.py
│   │   ├── query_generator.py  # Modül 1: Akademik Sorgu Oluşturucu
│   │   ├── relevance_filter.py # Modül 2: Abstract Puanlama ve Eleme
│   │   ├── pdf_processor.py    # Modül 3: PDF Okuma ve Metin Bölümleme (Chunking)
│   │   └── vector_store.py     # Modül 3: Vektör Veri Tabanı (ChromaDB)
│   └── functions/
│       ├── __init__.py
│       ├── summarizer.py       # Fonksiyon 1: Yapılandırılmış Standart Format Özetleyici
│       └── synthesis.py        # Fonksiyon 2: Karşılaştırmalı Sentez RAG
```

---

## 2. Sistem Modülleri ve Süreç Algoritmaları

### Modül 1: Akademik Sorgu Oluşturucu (Query Generator)
Kullanıcının girdiği araştırma konusundan geniş kapsamlı, optimize edilmiş bir Scopus arama sorgusu türetir.

*   **Süreç Algoritması:**
    1. Kullanıcı arayüze konuyu girer.
    2. LLM'e (Gemini API) konunun akademik eş anlamlıları, ilgili teknik terimleri, kısaltmaları ve alt dalları türettirilir.
    3. Türetilen terimler `TITLE-ABS-KEY(string)` formatında mantıksal operatörlerle (`OR`, `AND`) birleştirilir.
    4. Kullanıcıya Streamlit ekranında düzenlenebilir ve onaylanabilir bir arama sorgusu (string) sunulur.
*   **LLM Çıktı Şeması (Pydantic):**
    ```python
    from pydantic import BaseModel, Field
    from typing import List

    class QueryTuning(BaseModel):
        synonyms: List[str] = Field(description="Konunun akademik eş anlamlıları")
        technical_terms: List[str] = Field(description="Teknik terimler ve terminoloji")
        acronyms: List[str] = Field(description="Konuyla ilgili standart kısaltmalar")
        sub_branches: List[str] = Field(description="İlgili alt dallar veya uygulama alanları")
        proposed_scopus_query: str = Field(description="Oluşturulan nihai TITLE-ABS-KEY(...) sorgusu")
    ```

### Modül 2: Scopus Veri Toplama ve Abstract Eleme (Relevance Filter)
Arama sorgusuna göre Scopus API'den dönen çalışmaları LLM ile akademik alaka düzeyine göre filtreler.

*   **Süreç Algoritması:**
    1. Onaylanan sorgu ile Scopus Search API (`https://api.elsevier.com/content/search/scopus`) tetiklenir.
    2. Dönen JSON verisinden makalelerin `dc:title` (Başlık), `dc:creator` (Yazar), `prism:coverDate` (Tarih), `prism:doi` (DOI) ve `description` (Abstract) alanları ayıklanır.
    3. Her bir abstract, **Alaka Düzeyi Filtreleme Promptu** ile LLM'e gönderilir.
    4. LLM, makaleyi araştırma konusuyla alakasına göre 0-100 arasında puanlar ve kısa bir gerekçe üretir.
    5. Streamlit arayüzünde puanına göre sıralı bir makale listesi checkbox'larla listelenir. Kullanıcı indirilecek makaleleri seçer.
*   **LLM Filtreleme Şeması (Pydantic):**
    ```python
    class RelevanceScore(BaseModel):
        score: int = Field(description="Makalenin alaka düzeyi puanı (0-100)")
        reasoning: str = Field(description="Puanlamanın kısa akademik gerekçesi (Maksimum 2 cümle)")
    ```

### Modül 3: PDF İndirme, Metin Ayıklama (Parsing) ve Vektörleştirme
Seçilen makalelerin tam metinlerine erişir, parse eder ve lokal vektör tabanına kaydeder.

*   **Süreç Algoritması:**
    1. **PDF Erişim Katmanı & Fallback'ler:**
       * DOI numarası kullanılarak Scopus Full-Text API (`https://api.elsevier.com/content/article/doi/{doi}`) sorgulanır.
       * Eğer kurumsal erişim hatası alınırsa (HTTP 403) veya API başarısız olursa, alternatif olarak Unpaywall API veya açık erişim PDF linkleri taranır.
       * Uç durumda PDF indirilemezse, kullanıcıya Streamlit arayüzünde ilgili makalenin DOI/Başlık bilgisi belirtilerek "Lokal PDF Yükleme" alanı sunulur.
    2. **Metin Okuma (Parsing):** İndirilen/yüklenen PDF'ler, çift sütunlu akademik şablonların okuma sırasını bozmayacak şekilde `fitz` (PyMuPDF) ile okunur.
    3. **Metin Bölümleme (Chunking):** Anlam bütünlüğünü korumak adına metinler `chunk_size=1000` karakter ve `chunk_overlap=200` karakter olacak şekilde parçalanır.
    4. **Meta-veri Kaydı:** Her parçaya (chunk) ait meta-veri sözlüğüne makalenin DOI'si, Başlığı, Yazarı ve Yılı eklenir:
       `metadata={"doi": doi, "title": title, "authors": authors, "year": year}`
    5. **Vektör Veri Tabanı:** Parçalar Gemini Embedding API kullanılarak vektörleştirilir ve lokal `ChromaDB` (Persistent Client) veritabanına kaydedilir.

---

## 3. Özel Analitik Fonksiyonlar

### Fonksiyon 1: Yapılandırılmış Standart Format Özetleyici (Structured Summarizer)
Seçilen makaleleri, kullanıcının arayüzde belirlediği katı bir şablona uygun olarak analiz eder ve özetler.

*   **Giriş Parametreleri:** `target_pdf_chunks: List[str]`, `user_defined_format: str`
*   **Sistem Promptu:**
    ```text
    Sen kıdemli bir akademik analist ve metodoloji uzmanısın. Görevin, sana sunulan akademik makale metnini, dışarıdan hiçbir bilgi eklemeden (halüsinasyon üretmeden), yalnızca metne sadık kalarak aşağıdaki şablona göre analiz etmektir.
    
    Eğer metinde ilgili şablon maddesine dair bir bilgi yoksa, o maddeyi silme; karşısına "Metinde bu bilgiye yer verilmemiştir" yaz.
    
    ANALİZ EDİLECEK FORMAT:
    {user_defined_format}
    
    MAKALE METNİ:
    {article_text}
    
    KURALLAR:
    1. Yanıtı doğrudan şablon maddeleriyle başlat, giriş veya açıklama cümlesi yazma.
    2. Analiz ettiğin bulguları ve iddiaları raporlarken metindeki yazar isimlerini ve yılı akademik atıf kurallarına uygun olarak kullan (Örn: [Yazar, Yıl]).
    3. Nesnel, akademik ve analitik bir dil kullan.
    ```

### Fonksiyon 2: Karşılaştırmalı Sentez ve Dinamik Matris Oluşturucu (Comparative Synthesis RAG)
Taranan literatür havuzu üzerinde RAG çalıştırarak analitik soruları yanıtlar ve karşılaştırmalı sentez tablosu üretir.

*   **Giriş Parametreleri:** `user_analytical_query: str`
*   **Süreç Algoritması:**
    1. Kullanıcı sorgusu vektörleştirilir.
    2. ChromaDB'den en yakın `k` adet chunk (Varsayılan `k=20`) çağrılır.
    3. Çağrılan chunk'lar ait oldukları makale meta-verileriyle gruplanır.
    4. LLM, bu kaynakları çapraz referanslayarak sentezler ve dinamik bir tablo formatına döker.
*   **Sistem Promptu:**
    ```text
    Sen bir Systematic Literature Review (SLR) otomasyon ajanısın. Sana sunulan makale parçalarını (bağlamı) inceleyerek kullanıcının araştırma sorusuna yanıt veren sentezlenmiş bir rapor ve teknik bir karşılaştırma matrisi (tablo) oluşturacaksın.
    
    KULLANICI ARAŞTIRMA SORUSU:
    {user_analytical_query}
    
    SAĞLANAN BİLİMSEL BAĞLAM (DÖKÜMAN PARÇALARI):
    {retrieved_context}
    
    RAPORLAMA VE TABLO KURALLARI:
    1. Çıktı iki bölümden oluşmalıdır: "1. Analitik Sentez Raporu" ve "2. Karşılaştırmalı Literatür Matrisi".
    2. "Analitik Sentez Raporu" kısmında, dökümanlar arasındaki ortak noktaları, çelişkileri ve literatürdeki boşlukları (research gaps) sentezle. Metin içindeki her iddiayı ilgili çalışmaya atıf yaparak destekle (Örn: [DOI veya Yazar, Yıl]).
    3. "Karşılaştırmalı Literatür Matrisi" kısmında, Markdown formatında bir tablo oluştur. Tablo sütunları kullanıcının sorusuna doğrudan yanıt veren spesifik değişkenleri içermelidir (Örn: Çalışma/Atıf, Uygulama Senaryosu, Tehdit Modeli, Güvenlik Mekanizması/Önlemi).
    4. Sadece sağlanan bağlamdaki verileri kullan. Eğer bir çalışmada talep edilen detay yoksa tabloda o hücreye "Belirtilmemiş" yaz. Halüsinasyon kesinlikle yasaktır.
    ```

---

## 4. Hata Yönetimi ve Edge-Case (Uç Durum) Protokolleri

1.  **Scopus API Hız Sınırı (Rate Limiting - HTTP 429):** API isteklerini yapan fonksiyonlar, `tenacity` veya benzeri bir kütüphane ile sarmalanır. HTTP 429 alındığında üssel bekleme süresiyle (exponential backoff) otomatik yeniden deneme yapılır.
2.  **Eksik/Boş Abstract:** Scopus'tan dönen kayıtta abstract alanı boşsa, LLM istek adımı pas geçilerek alaka puanı doğrudan 0 atanır ve sistemin çökmesi engellenir.
3.  **Büyük PDF Dosyaları ve Token Limitleri (Context Overflow):** Fonksiyon 1 çalışırken, bir makalenin tam metni LLM'in bağlam penceresini aşabilir. Bu durumda Map-Reduce stratejisi uygulanır: PDF bölümlere ayrılıp özetlenir, ardından bu özetler nihai formatta birleştirilir.
4.  **Tablo Hizalama ve Markdown Kırılmaları:** LLM'den alınan RAG tablolarının bütünlüğü için, tablo yapısının string manipülasyonu ile kırılması engellenmeli ve LLM çıktısı Pydantic modelleri veya JSON modunda doğrulanmalıdır.

---

## 5. Vibe Coding Geliştirme Yönergesi

Geliştirici yapay zeka ajanı, bu yönergelere uymakla yükümlüdür:

1.  **OOP ve SOLID:** Her modül bağımsız bir Python sınıfı olarak tasarlanmalıdır (`ScopusClient`, `GeminiClient`, `VectorStoreManager`, `RelevanceFilter`, vb.).
2.  **Type Hinting:** Tüm fonksiyon imzaları ve değişken tanımlarında kesinlikle tip ipuçları kullanılmalıdır.
3.  **Loglama:** Kod genelinde standart `logging` kütüphanesi kullanılmalı; `print()` fonksiyonundan kaçınılmalıdır.
4.  **Güvenlik:** API anahtarları kesinlikle kod içine yazılmamalı, `.env` dosyasından okunmalıdır.
5.  **Mock Desteği:** Scopus API kurumsal erişimi olmayan ortamlar için, `scopus_service.py` içinde mock arama ve mock abstract çekme fonksiyonları hazır bulundurulmalıdır.
