import logging
from pydantic import BaseModel, Field
from typing import List

from src.services.llm_service import LLMService

logger = logging.getLogger("SLR_App.QueryGenerator")

# Pydantic şeması
class QueryTuning(BaseModel):
    synonyms: List[str] = Field(description="Konunun akademik eş anlamlıları")
    technical_terms: List[str] = Field(description="Teknik terimler ve terminoloji")
    acronyms: List[str] = Field(description="Konuyla ilgili standart kısaltmalar")
    sub_branches: List[str] = Field(description="İlgili alt dallar veya uygulama alanları")
    proposed_scopus_query: str = Field(description="Oluşturulan nihai TITLE-ABS-KEY(...) sorgusu")

class QueryGenerator:
    """Kullanıcının araştırma konusundan Scopus uyumlu arama sorgusu üreten sınıf."""
    
    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service

    def generate_scopus_query(self, user_topic: str) -> QueryTuning:
        """Kullanıcının girdiği konuyu genişleterek yapılandırılmış sorgu çıktısı döndürür."""
        logger.info(f"'{user_topic}' konusu için akademik arama terimleri türetiliyor...")
        
        system_instruction = (
            "Sen akademik araştırmalarda uzmanlaşmış bir bilgi erişim (Information Retrieval) ve kütüphanecilik uzmanısın. "
            "Görevin, kullanıcının girdiği genel araştırma konusunu analiz edip, bunu Scopus veri tabanında taranabilecek "
            "en verimli ve geniş kapsamlı arama sorgusuna dönüştürmektir."
        )
        
        prompt = f"""
        Kullanıcının Araştırma Konusu: "{user_topic}"
        
        Lütfen bu konu için şunları yap:
        1. Konunun uluslararası akademik literatürde kullanılan tüm eş anlamlılarını (synonyms) belirle.
        2. İlgili teknik terimleri ve terminolojiyi (technical terms) çıkar.
        3. Konunun varsa standart akademik veya endüstriyel kısaltmalarını (acronyms) listele.
        4. Konunun ilgili alt dallarını ve uygulama senaryolarını (sub branches) türet.
        5. Tüm bu terimleri kullanarak geniş kapsamlı ve dengeli bir Scopus arama sorgusu tasarla.
        
        Scopus sorgusunu oluştururken şu kurallara kesinlikle uy:
        - `TITLE-ABS-KEY(term1 OR term2 AND term3...)` formatında olmalı.
        - Mantıksal operatörler (AND, OR) büyük harfle yazılmalı.
        - Çok kelimeli öbekler çift tırnak içinde olmalı, örn: "unmanned aerial vehicle".
        - Terimleri birleştirirken arama verimliliğini en üst düzeye çıkaracak mantıksal gruplamaları parantezlerle yap.
        - **ÖNEMLİ (Sıfır Sonuç Önleme):** Sorguyu çok fazla mantıksal parantez grubuyla (AND grupları) boğma. En fazla 3 ya da 4 ana konsept grubunu AND ile bağla (Örn: KonseptA AND KonseptB AND KonseptC). Her konsept grubu kendi içinde eş anlamlı kelimeleri OR ile birleştirmelidir. Çok fazla kısıtlayıcı grup eklenmesi arama sonuçlarını sıfıra indirecektir.
        
        Yanıtı tanımlanan JSON şemasına tam uygun şekilde üret.
        """
        
        try:
            # Yapılandırılmış çıktıyı LLMService üzerinden çağır
            result = self.llm_service.generate_structured(
                prompt=prompt,
                schema=QueryTuning,
                system_instruction=system_instruction,
                temperature=0.2
            )
            logger.info("Scopus arama sorgusu başarıyla üretildi.")
            return result
        except Exception as e:
            logger.error(f"Sorgu üretme aşamasında hata oluştu: {e}")
            # Hata durumunda temel bir fallback sorgu oluştur
            fallback_query = f'TITLE-ABS-KEY("{user_topic}")'
            return QueryTuning(
                synonyms=[user_topic],
                technical_terms=[user_topic],
                acronyms=[],
                sub_branches=[],
                proposed_scopus_query=fallback_query
            )
