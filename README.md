# AI-Academi: SLR Otomasyon Asistanı 🎓

AI-Academi, Sistematik Literatür Taraması (Systematic Literature Review - SLR) süreçlerini yapay zeka desteğiyle otomatikleştiren, makaleleri alaka düzeylerine göre sıralayan ve RAG (Retrieval-Augmented Generation) tabanlı literatür matrisleri/sentezleri oluşturan premium bir asistan aracıdır.

---

## 🚀 Docker ile Hızlı Kurulum ve Çalıştırma (Tek Adımda)

Hiç çalıştırmadığınız bir bilgisayarda bile Docker ve Docker Compose kuruluysa uygulamayı tek bir komutla ayağa kaldırabilirsiniz.

### 1. Hazırlık: Çevre Değişkenleri (.env)

Projede kullanılan API anahtarlarının ve hassas bilgilerin güvenliği için `.env` dosyası GitHub'a yüklenmez. Uygulamayı başlatmadan önce:

1. Proje ana dizinindeki `.env.template` dosyasını kopyalayın ve adını `.env` yapın.
2. `.env` dosyasını bir metin editörüyle açarak içerisine kendi API anahtarlarınızı girin:

```env
# Google Gemini API Key (Zorunlu)
GEMINI_API_KEY=your_gemini_api_key_here

# Elsevier Scopus API Key (Zorunlu)
# Not: Eğer anahtarınız yoksa sistem otomatik olarak simüle (mock) veri modunda çalışacaktır.
SCOPUS_API_KEY=your_scopus_api_key_here
```

### 2. Uygulamayı Başlatma

Terminal/PowerShell açın ve proje dizininde şu komutu çalıştırın:

```bash
docker compose up --build
```

Bu komut:
- Gerekli sistem bağımlılıklarını (ve PDF'leri indirmek için arka planda çalışan Chromium tarayıcıyı) içeren Docker imajını hazırlar.
- Bağımlı python paketlerini yükler.
- Uygulamayı `http://localhost:8501` adresinden yayına açar.
- `data/` (ChromaDB veritabanı, indirilen PDF'ler) ve `logs/` (sistem günlükleri) klasörlerini yerel makinenizle eşitler (Volume mount). Böylece container silinse bile verileriniz kaybolmaz.

Uygulamaya erişmek için tarayıcınızda şu adresi açın:
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 🛠️ Yerel Kurulum (Docker Olmadan)

Eğer projeyi yerel bilgisayarınızda bir Python sanal ortamında (virtual environment) çalıştırmak isterseniz:

### 1. Python Sanal Ortamı Oluşturma ve Aktifleştirme

```bash
# Sanal ortam oluştur
python -m venv .venv

# Aktifleştir (Windows)
.venv\Scripts\activate

# Aktifleştir (macOS/Linux)
source .venv/bin/activate
```

### 2. Bağımlılıkların Kurulumu

```bash
pip install -r requirements.txt
```

### 3. Çevre Değişkenleri

Yerel kurulumda da `.env.template` dosyasından türettiğiniz `.env` dosyasının ana dizinde bulunması gerekmektedir.

### 4. Uygulamayı Başlatma

```bash
streamlit run src/main.py
```

---

## 📂 Proje Yapısı

```text
├── data/                  # ChromaDB veritabanı ve indirilen PDF'ler (Git tarafından yoksayılır)
├── logs/                  # Uygulama logları (Git tarafından yoksayılır)
├── src/
│   ├── core/              # Vektör veri tabanı yönetimi, PDF işleme ve filtreleme çekirdek kodları
│   ├── functions/         # Makale özetleyici ve Karşılaştırmalı Sentez RAG özellikleri
│   ├── services/          # Gemini LLM, Scopus API ve PDF indirme servisleri
│   ├── config.py          # Yapılandırma ve çevre değişkenlerinin yüklenmesi
│   └── main.py            # Streamlit arayüzü ve ana giriş noktası
├── Dockerfile             # Docker imajı yapılandırması
├── docker-compose.yml     # Çoklu container / volume / env yapılandırması
├── requirements.txt       # Python bağımlılık listesi
└── .gitignore             # Hassas verilerin Git'e gitmesini engelleyen dosya
```

## 🔒 Güvenlik Notu

Proje içindeki `.env` dosyası kesinlikle GitHub veya başka bir uzak depoya (repository) gönderilmemelidir. `.gitignore` dosyası bunu otomatik olarak engelleyecek şekilde yapılandırılmıştır.
Uzak depoya kod yüklemeden önce `git status` komutuyla `.env` dosyasının listelenmediğinden emin olabilirsiniz.
