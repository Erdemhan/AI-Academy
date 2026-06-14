import logging
from typing import List, Optional

from src.services.llm_service import LLMService

logger = logging.getLogger("SLR_App.Summarizer")

class StructuredSummarizer:
    """Akademik makaleleri kullanıcı şablonuna göre analiz eden ve özetleyen sınıf."""
    
    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service

    def summarize_article(self, pdf_chunks: List[str], user_defined_format: str, doi: Optional[str] = None, workspace_name: Optional[str] = None) -> str:
        """Makale PDF'ini veya parçalarını tek bir verimli API çağrısıyla belirlenen akademik şablonda özetler."""
        if not pdf_chunks and not doi:
            logger.warning("Özetlenecek makale içeriği veya DOI bulunamadı.")
            return "Özetlenecek döküman veya metin boş."

        # 1. Öncelik: Yerel PDF Dosyasını Gemini File API ile Yükleme ve Doğrudan Analiz Etme
        pdf_path = None
        if doi:
            from src.config import PDF_DOWNLOAD_DIR
            from pathlib import Path
            doi_safe = doi.replace("/", "_")
            
            # A. Workspace klasöründeki konumu kontrol et
            if workspace_name:
                possible_path = Path(PDF_DOWNLOAD_DIR) / workspace_name / f"{doi_safe}.pdf"
                if possible_path.exists():
                    pdf_path = str(possible_path)
            
            # B. Kök dizindeki eski konumu kontrol et
            if not pdf_path:
                possible_path = Path(PDF_DOWNLOAD_DIR) / f"{doi_safe}.pdf"
                if possible_path.exists():
                    pdf_path = str(possible_path)
                    
            # C. Genel arama: Tüm alt klasörleri tara (eğer başka bir klasördeyse)
            if not pdf_path:
                for path in Path(PDF_DOWNLOAD_DIR).rglob(f"{doi_safe}.pdf"):
                    pdf_path = str(path)
                    break

        if pdf_path:
            logger.info(f"Makale PDF dosyası yerel olarak bulundu: {pdf_path}. Gemini File API ile yükleniyor...")
            try:
                import google.generativeai as genai
                
                # Dosyayı buluta yükle
                uploaded_file = genai.upload_file(path=pdf_path, mime_type="application/pdf")
                logger.info(f"Dosya Gemini File API'ye yüklendi: {uploaded_file.name}")
                
                system_instruction = (
                    "Sen kıdemli bir akademik analist ve metodoloji uzmanısın. Görevin, sana sunulan akademik makale dökümanını, "
                    "dışarıdan hiçbir bilgi eklemeden (halüsinasyon üretmeden), yalnızca dökümana sadık kalarak verilen şablona göre analiz etmektir."
                )
                
                prompt = f"""
                Eğer sunulan dökümanda ilgili şablon maddesine dair bir bilgi yoksa, o maddeyi silme; karşısına "Metinde bu bilgiye yer verilmemiştir" yaz.
                
                ANALİZ EDİLECEK ŞABLON FORMATI:
                {user_defined_format}
                
                KURALLAR:
                1. Yanıtı doğrudan şablon maddeleriyle başlat, giriş veya açıklama cümlesi yazma.
                2. Analiz ettiğin bulguları ve iddiaları raporlarken metindeki yazar isimlerini ve yılı akademik atıf kurallarına uygun olarak kullan (Örn: [Yazar, Yıl]).
                3. Nesnel, akademik ve analitik bir dil kullan.
                """
                
                logger.info("gemini-2.5-pro modeli ile doğrudan PDF üzerinden tekil çağrı yapılarak özet üretiliyor...")
                model = genai.GenerativeModel("gemini-2.5-pro", system_instruction=system_instruction)
                response = model.generate_content(
                    [uploaded_file, prompt],
                    generation_config={"temperature": 0.1}
                )
                
                # Dosyayı buluttan hemen temizle (çevre dostu ve güvenli)
                try:
                    genai.delete_file(uploaded_file.name)
                    logger.info("Yüklenen dosya Gemini sunucularından başarıyla temizlendi.")
                except Exception as del_err:
                    logger.warning(f"Dosya silinirken hata oluştu: {del_err}")
                    
                return response.text
                
            except Exception as e:
                logger.error(f"Gemini File API ile doğrudan PDF analizi başarısız oldu: {e}. Metin özetleme yöntemine geçiliyor...")

        # 2. Öncelik/Fallback: PDF Bulunamadıysa Tüm Metin Parçalarını Birleştirip Tek İstekte Gönderme
        full_text = "\n".join(pdf_chunks)
        char_count = len(full_text)
        
        logger.info(f"Makale metni üzerinden tek seferde özetleniyor. Toplam karakter sayısı: {char_count}")
        
        # Gemini 1.5/2.5 modellerinin devasa hafıza pencereleri (1M+ token) sayesinde,
        # metin ne kadar büyük olursa olsun pahalı ve yavaş Map-Reduce döngülerine girmeden
        # tek bir API çağrısıyla hem en kararlı hem de en ekonomik özet elde edilir.
        return self._run_summarizer_prompt(full_text, user_defined_format)

    def _run_summarizer_prompt(self, article_text: str, user_defined_format: str) -> str:
        """Doğrudan LLM'e makale metnini ve şablonu tek istekte göndererek özet üretir."""
        system_instruction = (
            "Sen kıdemli bir akademik analist ve metodoloji uzmanısın. Görevin, sana sunulan akademik makale metnini, "
            "dışarıdan hiçbir bilgi eklemeden (halüsinasyon üretmeden), yalnızca metne sadık kalarak verilen şablona göre analiz etmektir."
        )
        
        prompt = f"""
        Eğer metinde ilgili şablon maddesine dair bir bilgi yoksa, o maddeyi silme; karşısına "Metinde bu bilgiye yer verilmemiştir" yaz.
        
        ANALİZ EDİLECEK FORMAT:
        {user_defined_format}
        
        MAKALE METNİ:
        {article_text}
        
        KURALLAR:
        1. Yanıtı doğrudan şablon maddeleriyle başlat, giriş veya açıklama cümlesi yazma.
        2. Analiz ettiğin bulguları ve iddiaları raporlarken metindeki yazar isimlerini ve yılı akademik atıf kurallarına uygun olarak kullan (Örn: [Yazar, Yıl]).
        3. Nesnel, akademik ve analitik bir dil kullan.
        """
        
        try:
            return self.llm_service.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                model_name="gemini-2.5-pro", # Pro modeli tercih edilir
                temperature=0.1
            )
        except Exception as e:
            logger.warning(f"gemini-2.5-pro ile özetleme başarısız oldu: {e}. gemini-2.5-flash ile tekrar deneniyor...")
            return self.llm_service.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                model_name="gemini-2.5-flash",
                temperature=0.1
            )
