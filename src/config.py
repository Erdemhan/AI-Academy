import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# .env dosyasını yükle
load_dotenv()

# Temel Klasör Yapısı
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"

# logs klasörünü oluştur
LOGS_DIR.mkdir(exist_ok=True)

# Logging Yapılandırması
log_format = "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "app.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("SLR_App")
logger.info("Sistem başlatılıyor, yapılandırmalar yükleniyor...")

# Çevre Değişkenleri ve Konfigürasyonlar
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
SCOPUS_API_KEY = os.getenv("SCOPUS_API_KEY", "")
SCOPUS_INST_TOKEN = os.getenv("SCOPUS_INST_TOKEN", "")

# Varsayılan klasör yolları (çevre değişkenlerinden ezilebilir)
DEFAULT_VECTOR_DB_PATH = str(DATA_DIR / "chroma_db")
DEFAULT_PDF_DOWNLOAD_DIR = str(DATA_DIR / "pdfs")

VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", DEFAULT_VECTOR_DB_PATH)
PDF_DOWNLOAD_DIR = os.getenv("PDF_DOWNLOAD_DIR", DEFAULT_PDF_DOWNLOAD_DIR)

# Gerekli alt klasörleri oluştur
Path(VECTOR_DB_PATH).mkdir(parents=True, exist_ok=True)
Path(PDF_DOWNLOAD_DIR).mkdir(parents=True, exist_ok=True)

logger.info(f"Yapılandırma yüklendi. PDF Dizin: {PDF_DOWNLOAD_DIR}, Vektör DB: {VECTOR_DB_PATH}")

# Yapılandırmaları doğrulama
if not GEMINI_API_KEY:
    logger.warning("GEMINI_API_KEY çevre değişkeni bulunamadı. LLM servisleri çalışmayabilir.")
if not SCOPUS_API_KEY:
    logger.warning("SCOPUS_API_KEY çevre değişkeni bulunamadı. Scopus entegrasyonu mock (sahte) veri modunda çalışacak.")
