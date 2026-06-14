import logging
import json
from pydantic import BaseModel, Field
from typing import List, Dict, Any

from src.services.llm_service import LLMService

logger = logging.getLogger("SLR_App.RelevanceFilter")

# Pydantic Şemaları
class ArticleEvaluation(BaseModel):
    temp_id: str = Field(description="Değerlendirilen makalenin geçici kimliği (örn: art_0)")
    title_passed: bool = Field(description="Makale başlığı araştırma konusuyla en azından dolaylı olarak alakalı mı? (True/False)")
    title_reasoning: str = Field(description="Başlık elemesinin kısa akademik gerekçesi (Maksimum 1 cümle)")
    abstract_score: int = Field(description="Başlık geçtiyse (title_passed=True) abstract alaka puanı (0-100), geçmediyse 15")
    abstract_reasoning: str = Field(description="Başlık geçtiyse abstract alaka gerekçesi (Maksimum 2 cümle), geçmediyse başlık gerekçesi")

class BatchEvaluationResponse(BaseModel):
    evaluations: List[ArticleEvaluation] = Field(description="Tüm makalelerin iki aşamalı değerlendirme listesi")

class TitleEvaluation(BaseModel):
    temp_id: str = Field(description="Değerlendirilen makalenin geçici kimliği (örn: art_0)")
    relevance_score: int = Field(description="Makale başlığının araştırma konusuyla alaka puanı (0-100)")
    reasoning: str = Field(description="Bu başlığa verilen puanın kısa akademik gerekçesi (Maksimum 1 cümle)")

class BatchTitleEvaluationResponse(BaseModel):
    evaluations: List[TitleEvaluation] = Field(description="Tüm makalelerin başlık alaka değerlendirme listesi")

class AbstractEvaluation(BaseModel):
    temp_id: str = Field(description="Değerlendirilen makalenin geçici kimliği (örn: art_0)")
    relevance_score: int = Field(description="Makale abstract'ının araştırma konusuyla alaka puanı (0-100)")
    reasoning: str = Field(description="Bu abstract'a verilen puanın detaylı akademik gerekçesi (Maksimum 2 cümle)")

class BatchAbstractEvaluationResponse(BaseModel):
    evaluations: List[AbstractEvaluation] = Field(description="Tüm makalelerin abstract alaka değerlendirme listesi")

class RelevanceFilter:
    """Makale abstractlarını ve başlıklarını toplu ve iki aşamalı olarak tek istekte LLM ile analiz edip alaka düzeyine göre sıralayan sınıf."""
    
    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service

    def filter_and_rank(self, topic: str, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Tüm makale listesini TEK BİR TOPLU çağrıyla iki aşamalı (Başlık + Abstract) taramadan geçirir ve sıralar."""
        if not articles:
            return []
            
        logger.info(f"{len(articles)} adet makale için TOPLU ve İKİ AŞAMALI eleme süreci başlatılıyor...")
        
        try:
            # 1. Makaleleri geçici kimliklerle (temp_id) ilişkilendirip hafif bir gönderim listesi hazırla
            articles_to_send = []
            id_to_article = {}
            
            for idx, article in enumerate(articles):
                temp_id = f"art_{idx}"
                articles_to_send.append({
                    "temp_id": temp_id,
                    "title": article.get("title", "No Title"),
                    "abstract": article.get("abstract", "")
                })
                id_to_article[temp_id] = article
                
            # 2. Toplu prompt oluştur
            system_instruction = (
                "Sen kıdemli bir akademik hakem ve literatür tarama (SLR) uzmanısın. "
                "Görevin, sana sunulan makale listesindeki her bir çalışmanın başlık ve abstract bilgilerini araştırma konusuyla "
                "karşılaştırıp makalelerin bu araştırma için alaka düzeyini (relevance score) belirlemektir."
            )
            
            prompt = f"""
            ARAŞTIRMA KONUSU:
            "{topic}"
            
            ANALİZ EDİLECEK MAKALELER:
            {json.dumps(articles_to_send, ensure_ascii=False, indent=2)}
            
            Lütfen yukarıdaki listedeki her bir makaleyi araştırma konusuyla alakasına göre iki aşamalı olarak değerlendir:
            
            1. AŞAMA (Başlık Elemesi - Hızlı Karar):
               - Makale başlığı konuyla en azından dolaylı veya doğrudan alakalı bir çalışma vaat ediyor mu? (title_passed = True / False)
               - Konuyla tamamen alakasız, çok farklı bir uzmanlık alanındaysa veya bağlam tamamen kopuksa "False" yap.
               - En ufak bir alaka, dolaylı ilişki veya yan unsur barındırıyorsa derin inceleme için "True" yap.
               
            2. AŞAMA (Abstract Elemesi - Derin Analiz):
               - Eğer title_passed "True" ise, abstract'ı da okuyarak 0 ile 100 arasında bir alaka puanı (abstract_score) belirle:
                 * 90-100: Doğrudan ve ana odak olarak bu konuyu ele alıyor.
                 * 70-89: Konuyla son derece alakalı, önemli katkılar sağlıyor.
                 * 40-69: Dolaylı olarak alakalı veya sadece yan unsur olarak bahsediyor.
                 * 0-39: Konuyla alakasız veya tamamen farklı bir alana odaklanıyor.
               - Eğer title_passed "False" ise, abstract_score değerini 15 olarak ata ve abstract_reasoning olarak başlık gerekçesini yaz.
               
            Yanıtı tanımlanan JSON şemasına tam uygun şekilde üret. Tüm makalelerin 'temp_id' değerlerini koruduğundan emin ol.
            """
            
            logger.info("Gemini API'ye tekil toplu puanlama isteği gönderiliyor (gemini-2.5-flash)...")
            batch_result = self.llm_service.generate_structured(
                prompt=prompt,
                schema=BatchEvaluationResponse,
                system_instruction=system_instruction,
                model_name="gemini-2.5-flash",
                temperature=0.1
            )
            
            # 3. Sonuçları orijinal makalelerle eşleştir
            ranked_articles = []
            evaluations_dict = {ev.temp_id: ev for ev in batch_result.evaluations}
            
            for temp_id, article in id_to_article.items():
                scored_article = article.copy()
                evaluation = evaluations_dict.get(temp_id)
                
                if evaluation:
                    scored_article["title_relevance_passed"] = evaluation.title_passed
                    scored_article["title_relevance_reasoning"] = evaluation.title_reasoning
                    
                    if not evaluation.title_passed:
                        scored_article["relevance_score"] = 15
                        scored_article["relevance_reasoning"] = f"[Başlık Elemesinde Elendi] {evaluation.title_reasoning}"
                    else:
                        scored_article["relevance_score"] = evaluation.abstract_score
                        scored_article["relevance_reasoning"] = evaluation.abstract_reasoning
                else:
                    # Eşleşme hatası durumunda güvenli default değer ata
                    scored_article["relevance_score"] = 50
                    scored_article["relevance_reasoning"] = "Toplu puanlama sırasında eşleştirme hatası oluştu."
                    
                ranked_articles.append(scored_article)
                
            # Puanına göre azalan sırada sırala
            ranked_articles.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
            logger.info("Tüm makaleler tek bir toplu çağrıyla başarıyla değerlendirildi ve sıralandı.")
            return ranked_articles
            
        except Exception as e:
            logger.error(f"Toplu eleme işlemi sırasında hata oluştu: {e}. Güvenli default değerler atanıyor...")
            # Hata durumunda tüm makalelere default değer ata
            fallback_articles = []
            for article in articles:
                scored = article.copy()
                scored["relevance_score"] = 50
                scored["relevance_reasoning"] = f"Toplu analiz sırasında hata oluştu, manuel inceleme önerilir: {e}"
                fallback_articles.append(scored)
            return fallback_articles

    def filter_by_titles(self, topic: str, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Büyük hacimli (100-300) makale listesinin sadece başlıklarını Gemini ile değerlendirip alaka puanı atar."""
        if not articles:
            return []
            
        logger.info(f"{len(articles)} adet makale için BAŞLIK BAZLI eleme süreci başlatılıyor...")
        
        # 1. Makaleleri geçici kimliklerle (temp_id) ilişkilendir
        id_to_article = {}
        articles_to_send = []
        for idx, article in enumerate(articles):
            temp_id = f"art_{idx}"
            articles_to_send.append({
                "temp_id": temp_id,
                "title": article.get("title", "No Title")
            })
            id_to_article[temp_id] = article
            
        # 2. Gemini API çıkış sınırını aşmamak için makaleleri 50'lik paketlere (batch) böl
        batch_size = 50
        ranked_articles = []
        
        system_instruction = (
            "Sen kıdemli bir akademik hakem ve literatür tarama (SLR) uzmanısın. "
            "Görevin, sana sunulan makale başlıklarını araştırma konusuyla karşılaştırıp "
            "başlıkların bu araştırma için alaka düzeyini (relevance score) belirlemektir."
        )
        
        for i in range(0, len(articles_to_send), batch_size):
            batch = articles_to_send[i:i + batch_size]
            logger.info(f"Başlık elemesi paketi gönderiliyor: {i + 1} - {min(i + batch_size, len(articles_to_send))} / {len(articles_to_send)}")
            
            prompt = f"""
            ARAŞTIRMA KONUSU:
            "{topic}"
            
            ANALİZ EDİLECEK MAKALELER (SADECE BAŞLIKLAR):
            {json.dumps(batch, ensure_ascii=False, indent=2)}
            
            Lütfen yukarıdaki listedeki her bir makale başlığını araştırma konusuyla alakasına göre değerlendir ve 0 ile 100 arasında bir alaka puanı (relevance_score) belirle:
            - 90-100: Başlık doğrudan ve açıkça bu konuyu ele alan bir çalışma vaat ediyor.
            - 70-89: Başlık konuyla son derece alakalı, önemli katkılar sağlayabilecek bir çalışma vaat ediyor.
            - 50-69: Başlık dolaylı olarak alakalı veya yan unsurlar barındırıyor.
            - 0-49: Başlık konuyla alakasız veya tamamen farklı bir akademik alana odaklanıyor.
            
            Yanıtı tanımlanan JSON şemasına tam uygun şekilde üret. Tüm makalelerin 'temp_id' değerlerini koruduğundan emin ol.
            """
            
            try:
                batch_result = self.llm_service.generate_structured(
                    prompt=prompt,
                    schema=BatchTitleEvaluationResponse,
                    system_instruction=system_instruction,
                    model_name="gemini-2.5-flash",
                    temperature=0.1
                )
                
                evaluations_dict = {ev.temp_id: ev for ev in batch_result.evaluations}
                
                # Eşleştirme ve sonuç kaydı
                for b_item in batch:
                    temp_id = b_item["temp_id"]
                    article = id_to_article[temp_id].copy()
                    evaluation = evaluations_dict.get(temp_id)
                    
                    if evaluation:
                        article["relevance_score"] = evaluation.relevance_score
                        article["relevance_reasoning"] = evaluation.reasoning
                    else:
                        article["relevance_score"] = 50
                        article["relevance_reasoning"] = "Başlık analizinde LLM eşleşme hatası oluştu."
                        
                    ranked_articles.append(article)
                    
            except Exception as e:
                logger.error(f"Başlık eleme paketi ({i} - {i+batch_size}) analizinde hata oluştu: {e}")
                # Hata durumunda default değer ata ve devam et
                for b_item in batch:
                    temp_id = b_item["temp_id"]
                    article = id_to_article[temp_id].copy()
                    article["relevance_score"] = 50
                    article["relevance_reasoning"] = f"LLM analiz hatası nedeniyle varsayılan puan atandı: {str(e)}"
                    ranked_articles.append(article)
                    
        # Alaka puanına göre azalan sırada sırala
        ranked_articles.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        logger.info("Tüm başlıklar başarıyla değerlendirildi ve sıralandı.")
        return ranked_articles

    def filter_by_abstracts(self, topic: str, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Başlık elemesinden geçmiş (kullanıcı tarafından seçilmiş) makalelerin abstract'larını analiz eder."""
        if not articles:
            return []
            
        logger.info(f"{len(articles)} adet seçilen makale için ABSTRACT BAZLI detaylı analiz süreci başlatılıyor...")
        
        # 1. Makaleleri geçici kimliklerle (temp_id) ilişkilendir
        id_to_article = {}
        articles_to_send = []
        for idx, article in enumerate(articles):
            temp_id = f"art_{idx}"
            articles_to_send.append({
                "temp_id": temp_id,
                "title": article.get("title", "No Title"),
                "abstract": article.get("abstract", "")
            })
            id_to_article[temp_id] = article
            
        # 2. Gemini API çıkış sınırını aşmamak için makaleleri 25'lik paketlere (batch) böl
        batch_size = 25
        ranked_articles = []
        
        system_instruction = (
            "Sen kıdemli bir akademik hakem ve literatür tarama (SLR) uzmanısın. "
            "Görevin, sana sunulan makale abstract'larını araştırma konusuyla karşılaştırıp "
            "çalışmaların bu araştırma için detaylı alaka düzeyini (relevance score) belirlemektir."
        )
        
        for i in range(0, len(articles_to_send), batch_size):
            batch = articles_to_send[i:i + batch_size]
            logger.info(f"Abstract analizi paketi gönderiliyor: {i + 1} - {min(i + batch_size, len(articles_to_send))} / {len(articles_to_send)}")
            
            prompt = f"""
            ARAŞTIRMA KONUSU:
            "{topic}"
            
            ANALİZ EDİLECEK MAKALELER (BAŞLIK & ABSTRACT):
            {json.dumps(batch, ensure_ascii=False, indent=2)}
            
            Lütfen yukarıdaki listedeki her bir makaleyi abstract bilgisine göre detaylı değerlendir ve 0 ile 100 arasında nihai bir alaka puanı (relevance_score) belirle:
            - 90-100: Makale doğrudan ve ana odak olarak bu konuyu ele alan bir çalışmadır.
            - 70-89: Makale konuyla son derece alakalı, önemli katkılar ve bulgular sağlıyor.
            - 40-69: Makale dolaylı olarak alakalı veya sadece yan unsur olarak konudan bahsediyor.
            - 0-39: Makale konuyla alakasız veya tamamen farklı bir alana odaklanıyor.
            
            Yanıtı tanımlanan JSON şemasına tam uygun şekilde üret. Tüm makalelerin 'temp_id' değerlerini koruduğundan emin ol.
            """
            
            try:
                batch_result = self.llm_service.generate_structured(
                    prompt=prompt,
                    schema=BatchAbstractEvaluationResponse,
                    system_instruction=system_instruction,
                    model_name="gemini-2.5-flash",
                    temperature=0.1
                )
                
                evaluations_dict = {ev.temp_id: ev for ev in batch_result.evaluations}
                
                # Eşleştirme ve sonuç kaydı
                for b_item in batch:
                    temp_id = b_item["temp_id"]
                    article = id_to_article[temp_id].copy()
                    evaluation = evaluations_dict.get(temp_id)
                    
                    if evaluation:
                        article["relevance_score"] = evaluation.relevance_score
                        article["relevance_reasoning"] = evaluation.reasoning
                    else:
                        article["relevance_score"] = 50
                        article["relevance_reasoning"] = "Abstract analizinde LLM eşleşme hatası oluştu."
                        
                    ranked_articles.append(article)
                    
            except Exception as e:
                logger.error(f"Abstract analiz paketi ({i} - {i+batch_size}) analizinde hata oluştu: {e}")
                # Hata durumunda default değer ata
                for b_item in batch:
                    temp_id = b_item["temp_id"]
                    article = id_to_article[temp_id].copy()
                    article["relevance_score"] = 50
                    article["relevance_reasoning"] = f"LLM analiz hatası nedeniyle varsayılan puan atandı: {str(e)}"
                    ranked_articles.append(article)
                    
        # Alaka puanına göre azalan sırada sırala
        ranked_articles.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        logger.info("Tüm abstractlar başarıyla değerlendirildi ve sıralandı.")
        return ranked_articles
