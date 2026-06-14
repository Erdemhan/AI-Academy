import os
import time
import logging
import requests
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

from selenium import webdriver
from selenium.webdriver.common.by import By

from src.config import PDF_DOWNLOAD_DIR

logger = logging.getLogger("SLR_App.PDFDownloader")

class PDFDownloaderService:
    """Yayıncı sayfalarından ve açık erişim veritabanlarından otomatik PDF indirme servisi."""
    
    def __init__(self, download_dir: str = PDF_DOWNLOAD_DIR):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)
        
        # Tarayıcı indirmeleri için geçici klasör
        self.temp_dir = self.download_dir / "temp_downloads"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        self.driver = None

    def _init_driver(self, headless: bool = True):
        """Chrome veya Edge webdriver başlatır. İndirme ayarlarını otomatik yapılandırır."""
        self._close_driver()
        
        # Chrome/Edge indirme tercihleri: PDF'leri tarayıcıda açmak yerine doğrudan kaydet
        prefs = {
            "download.default_directory": str(self.temp_dir.resolve()),
            "download.prompt_for_download": False,
            "download.directory_upgrade": True,
            "plugins.always_open_pdf_externally": True,
            "plugins.plugins_list": [{"enabled": False, "name": "Chrome PDF Viewer"}]
        }
        
        # 1. Chrome'u dene
        try:
            logger.info("Chrome Webdriver başlatılıyor...")
            chrome_options = webdriver.ChromeOptions()
            if headless:
                chrome_options.add_argument("--headless=new")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            # Stealth options to bypass Cloudflare
            chrome_options.add_argument("--disable-blink-features=AutomationControlled")
            chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
            chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            chrome_options.add_experimental_option('useAutomationExtension', False)
            chrome_options.add_experimental_option("prefs", prefs)
            
            self.driver = webdriver.Chrome(options=chrome_options)
            logger.info("Chrome Webdriver başarıyla başlatıldı.")
            return
        except Exception as e:
            logger.warning(f"Chrome Webdriver başlatılamadı: {e}. Edge deneniyor...")
            
        # 2. Edge'i dene (Windows varsayılanı)
        try:
            logger.info("Edge Webdriver başlatılıyor...")
            edge_options = webdriver.EdgeOptions()
            if headless:
                edge_options.add_argument("--headless=new")
            edge_options.add_argument("--disable-gpu")
            edge_options.add_argument("--no-sandbox")
            edge_options.add_argument("--disable-dev-shm-usage")
            # Stealth options to bypass Cloudflare
            edge_options.add_argument("--disable-blink-features=AutomationControlled")
            edge_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
            edge_options.add_experimental_option("excludeSwitches", ["enable-automation"])
            edge_options.add_experimental_option('useAutomationExtension', False)
            edge_options.add_experimental_option("prefs", prefs)
            
            self.driver = webdriver.Edge(options=edge_options)
            logger.info("Edge Webdriver başarıyla başlatıldı.")
            return
        except Exception as e:
            logger.error(f"Edge Webdriver da başlatılamadı: {e}")
            self.driver = None

    def _close_driver(self):
        """Açık olan webdriver oturumunu kapatır."""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("Webdriver oturumu kapatıldı.")
            except Exception as e:
                logger.error(f"Webdriver kapatılırken hata: {e}")
            self.driver = None

    def _clear_temp_dir(self):
        """Geçici indirme dizinini temizler."""
        if self.temp_dir.exists():
            for item in self.temp_dir.glob("*"):
                try:
                    if item.is_file():
                        item.unlink()
                except Exception as e:
                    logger.warning(f"Geçici dosya temizlenemedi ({item.name}): {e}")

    def _normalize_filename(self, doi: str) -> str:
        """DOI numarasını dosya adı uyumlu hale getirir."""
        return doi.replace("/", "_").replace("\\", "_").replace(":", "_")

    def _wait_for_download(self, initial_files: set, timeout: int = 35) -> Optional[str]:
        """
        Geçici klasöre yeni bir PDF dosyası inmesini bekler.
        İndirme tamamlandığında dosya yolunu döner, zaman aşımında None döner.
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            current_files = set(os.listdir(self.temp_dir))
            # Aktif indirme uzantısı (.crdownload Chrome, .part Firefox/Edge) kontrolü
            in_progress = any(f.endswith(".crdownload") or f.endswith(".part") for f in current_files)
            
            # Yeni eklenen PDF dosyalarını tespit et
            new_pdfs = [
                f for f in current_files 
                if f.endswith(".pdf") and f not in initial_files
            ]
            
            if new_pdfs and not in_progress:
                file_path = self.temp_dir / new_pdfs[0]
                # Dosya yazımının bittiğinden emin olmak için boyut kararlılığını bekle
                try:
                    size1 = file_path.stat().st_size
                    time.sleep(0.5)
                    size2 = file_path.stat().st_size
                    if size1 == size2 and size2 > 0:
                        return str(file_path.resolve())
                except Exception:
                    pass
                    
            time.sleep(1)
            
        logger.warning("İndirme zaman aşımına uğradı.")
        return None

    def _download_via_unpaywall(self, doi: str, target_path: Path) -> bool:
        """1. Aşama: Unpaywall üzerinden ücretsiz açık erişim (Open Access) indirme."""
        if not doi or doi.startswith("10.mock/"):
            return False
            
        logger.info(f"Unpaywall üzerinden açık erişim kontrolü yapılıyor. DOI: {doi}")
        try:
            url = f"https://api.unpaywall.org/v2/{doi}"
            params = {"email": "slr-assistant@outlook.com"}
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                best_oa = data.get("best_oa_location")
                if best_oa:
                    pdf_url = best_oa.get("url_for_pdf")
                    if pdf_url:
                        logger.info(f"Unpaywall PDF URL'i buldu: {pdf_url}")
                        # requests ile indir
                        headers = {
                            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                        }
                        pdf_response = requests.get(pdf_url, headers=headers, timeout=20, stream=True)
                        if pdf_response.status_code == 200:
                            with open(target_path, "wb") as f:
                                for chunk in pdf_response.iter_content(chunk_size=8192):
                                    if chunk:
                                        f.write(chunk)
                            logger.info(f"Unpaywall ile doğrudan indirildi: {target_path.name}")
                            return True
        except Exception as e:
            logger.error(f"Unpaywall indirme hatası: {e}")
            
        return False

    def _download_via_selenium(self, doi: str, target_path: Path) -> bool:
        """2. Aşama: Selenium ile yayıncı sayfasına gidip indirmeyi tetikleme."""
        if not doi:
            return False
            
        if not self.driver:
            logger.error("Webdriver oturumu başlatılmamış.")
            return False
            
        self._clear_temp_dir()
        initial_files = set(os.listdir(self.temp_dir))
        
        doi_url = f"https://doi.org/{doi}"
        logger.info(f"Yayıncı sayfasına gidiliyor: {doi_url}")
        
        try:
            self.driver.get(doi_url)
            time.sleep(5)  # Sayfanın yüklenmesi ve yönlendirmelerin tamamlanması için bekle
            
            current_url = self.driver.current_url.lower()
            logger.info(f"Yönlendirilen URL: {self.driver.current_url}")
            
            # --- IEEE Xplore Özel Entegrasyonu ---
            if "ieeexplore.ieee.org" in current_url:
                import re
                m = re.search(r"document/(\d+)", current_url)
                if m:
                    arnumber = m.group(1)
                    stamp_url = f"https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber={arnumber}"
                    logger.info(f"IEEE Xplore makalesi tespit edildi. Stamp sayfasına yönlendiriliyor: {stamp_url}")
                    self.driver.get(stamp_url)
                    time.sleep(4)
                    try:
                        iframe = self.driver.find_element(By.TAG_NAME, "iframe")
                        pdf_src = iframe.get_attribute("src")
                        if pdf_src:
                            logger.info(f"IEEE iframe içindeki PDF adresi: {pdf_src}")
                            self.driver.get(pdf_src)
                            downloaded = self._wait_for_download(initial_files, timeout=40)
                            if downloaded:
                                shutil.move(downloaded, target_path)
                                logger.info(f"IEEE PDF başarıyla indirildi: {target_path.name}")
                                return True
                    except Exception as ieee_e:
                        logger.warning(f"IEEE iframe PDF çekme başarısız: {ieee_e}")
            
            # --- Genel Link Tarama ---
            links = []
            try:
                a_elements = self.driver.find_elements(By.TAG_NAME, "a")
                for a in a_elements:
                    try:
                        href = a.get_attribute("href")
                        text = a.text.lower()
                        if href:
                            links.append({"href": href, "text": text})
                    except Exception:
                        continue
            except Exception as e:
                logger.warning(f"Sayfadaki bağlantılar taranamadı: {e}")
                
            pdf_href = None
            
            # 1. Doğrudan .pdf uzantılı link kontrolü
            for l in links:
                href_lower = l["href"].lower()
                if href_lower.endswith(".pdf") or ".pdf?" in href_lower:
                    pdf_href = l["href"]
                    break
                    
            # 2. Popüler yayıncı şablonları
            if not pdf_href:
                for l in links:
                    href_lower = l["href"].lower()
                    if "link.springer.com/content/pdf/" in href_lower or \
                       "onlinelibrary.wiley.com/doi/pdf/" in href_lower or \
                       "sciencedirect.com" in href_lower and "/pdfft?" in href_lower or \
                       "mdpi.com" in href_lower and "/pdf" in href_lower or \
                       "nature.com/articles/" in href_lower and "/pdf" in href_lower:
                        pdf_href = l["href"]
                        break
                        
            # 3. Yazı tabanlı eşleşmeler
            if not pdf_href:
                for l in links:
                    text = l["text"]
                    if "download pdf" in text or "view pdf" in text or "full text pdf" in text or text.strip() == "pdf":
                        pdf_href = l["href"]
                        break
                        
            if pdf_href:
                logger.info(f"İndirilebilir PDF bağlantısı bulundu: {pdf_href}. Tetikleniyor...")
                self.driver.get(pdf_href)
                
                downloaded = self._wait_for_download(initial_files, timeout=35)
                if downloaded:
                    shutil.move(downloaded, target_path)
                    logger.info(f"PDF başarıyla indirildi: {target_path.name}")
                    return True
                    
            # 4. Alternatif: Sayfada "pdf" veya "download" geçen butonları tıklama denemesi
            logger.info("Doğrudan link ile indirme başlatılamadı. Buton tıklama deneniyor...")
            clicked = False
            for tag in ["a", "button"]:
                try:
                    elements = self.driver.find_elements(By.XPATH, f"//{tag}[contains(translate(text(), 'PDF', 'pdf'), 'pdf') or contains(translate(text(), 'Download', 'download'), 'download')]")
                    for elem in elements:
                        if elem.is_displayed() and elem.is_enabled():
                            self.driver.execute_script("arguments[0].scrollIntoView(true);", elem)
                            time.sleep(1)
                            elem.click()
                            logger.info(f"'{elem.text[:20]}' yazılı butona tıklandı.")
                            downloaded = self._wait_for_download(initial_files, timeout=25)
                            if downloaded:
                                shutil.move(downloaded, target_path)
                                logger.info(f"Buton tıklaması sonrası PDF başarıyla indirildi: {target_path.name}")
                                return True
                            clicked = True
                            break
                    if clicked:
                        break
                except Exception as click_e:
                    logger.warning(f"Buton tıklanırken hata: {click_e}")
                    
        except Exception as e:
            logger.error(f"Selenium ile PDF indirme sırasında hata: {e}")
            
        return False

    def download_paper(self, doi: str, title: str, headless: bool = True, workspace_name: Optional[str] = None) -> Optional[str]:
        """
        Bir makaleyi otomatik indirir. Önce Unpaywall, sonra Selenium kullanılır.
        Başarılı olursa yerel PDF dosyasının yolunu döner, aksi halde None.
        """
        if not doi:
            logger.warning("DOI numarası boş, otomatik indirme yapılamaz.")
            return None
            
        normalized_name = f"{self._normalize_filename(doi)}.pdf"
        
        # Hedef dizini belirle
        if workspace_name:
            workspace_dir = self.download_dir / workspace_name
            workspace_dir.mkdir(parents=True, exist_ok=True)
            target_path = workspace_dir / normalized_name
        else:
            target_path = self.download_dir / normalized_name
            
        # 1. Klasörde zaten indirilmişse doğrudan yolunu dön
        if target_path.exists():
            logger.info(f"Makale zaten yerelde kayıtlı: {target_path.name}")
            return str(target_path.resolve())
            
        # 2. Eski sürümlerde kök dizine indirilmişse, yeni alt klasöre taşı ve dön
        root_path = self.download_dir / normalized_name
        if root_path.exists():
            if workspace_name:
                try:
                    shutil.move(root_path, target_path)
                    logger.info(f"Makale kök dizinden alt klasöre taşındı: {target_path.name}")
                    return str(target_path.resolve())
                except Exception as move_err:
                    logger.error(f"Eski dosya taşınırken hata: {move_err}")
                    return str(root_path.resolve())
            else:
                return str(root_path.resolve())
            
        # 3. Aşama: Unpaywall (Açık Erişim)
        success = self._download_via_unpaywall(doi, target_path)
        if success:
            return str(target_path.resolve())
            
        # Mock DOI'ler için tarayıcı açmaya çalışma
        if doi.startswith("10.mock/"):
            logger.info(f"Mock DOI '{doi}' için Selenium aşaması atlanıyor.")
            return None
            
        # 4. Aşama: Selenium Webdriver (Yayıncı Sayfası)
        if not self.driver:
            self._init_driver(headless=headless)
            
        if self.driver:
            success = self._download_via_selenium(doi, target_path)
            if success:
                return str(target_path.resolve())
                
        return None

    def close(self):
        """Servisi kapatır ve tarayıcı oturumunu sonlandırır."""
        self._close_driver()
        self._clear_temp_dir()
