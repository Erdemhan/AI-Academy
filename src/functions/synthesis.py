import logging
from pydantic import BaseModel, Field
from typing import List, Dict, Any

from src.services.llm_service import LLMService
from src.core.vector_store import VectorStoreManager

logger = logging.getLogger("SLR_App.Synthesis")

# Pydantic Şemaları
class MatrixRow(BaseModel):
    citation: str = Field(description="Çalışma ve atıf bilgisi (Örn: [Zhang, 2025] veya DOI)")
    scenario: str = Field(description="Çalışmada ele alınan uygulama senaryosu (Örn: Akıllı Tarım, Askeri İHA)")
    threat_model: str = Field(description="Ele alınan tehdit modeli veya saldırı türleri (Örn: Eavesdropping, GPS Spoofing)")
    security_mechanism: str = Field(description="Önerilen güvenlik mekanizması / önlem (Örn: ECC, Blockchain, PUF)")

class SynthesisOutput(BaseModel):
    synthesis_report: str = Field(description="Analitik Sentez Raporu: Ortak noktalar, çelişkiler ve literatür boşlukları (Citations içermeli)")
    matrix: List[MatrixRow] = Field(description="Karşılaştırmalı Literatür Matrisi tablosunu oluşturacak satırların listesi")

class ComparativeSynthesisRAG:
    """Vektör veri tabanını sorgulayarak karşılaştırmalı RAG sentezi ve matris tablosu üreten sınıf."""
    
    def __init__(self, llm_service: LLMService, vector_store: VectorStoreManager):
        self.llm_service = llm_service
        self.vector_store = vector_store

    def generate_synthesis(self, user_analytical_query: str, k: int = 20) -> str:
        """Kullanıcı sorgusuna göre RAG çalıştırarak yapılandırılmış analiz ve tablo üretir."""
        logger.info(f"Sentez raporu üretiliyor. Sorgu: '{user_analytical_query}'")
        
        # 1. Vektör tabanından en yakın k adet chunk'ı çağır
        results = self.vector_store.search_similar(user_analytical_query, k=k)
        
        if not results:
            logger.warning("Vektör aramasından veri dönmedi. Boş sentez raporu üretiliyor.")
            return "Literatür havuzunda bu sorguyla ilgili yeterli veri bulunamadı. Lütfen önce makale ekleyin."
            
        # 2. Chunk'ları makalelerine göre grupla ve bağlam oluştur
        grouped_context = {}
        for res in results:
            meta = res["metadata"]
            doi = meta.get("doi", "unknown_doi")
            title = meta.get("title", "No Title")
            authors = meta.get("authors", "Unknown")
            year = meta.get("year", "Unknown")
            
            doc_key = f"{authors} ({year}) - {title} [DOI: {doi}]"
            
            if doc_key not in grouped_context:
                grouped_context[doc_key] = []
                
            grouped_context[doc_key].append(res["content"])
            
        # Bağlam metnini oluştur
        context_parts = []
        for doc_info, text_chunks in grouped_context.items():
            combined_chunks = "\n...\n".join(text_chunks)
            context_parts.append(f"KAYNAK DÖKÜMAN: {doc_info}\n\nİÇERİK PARÇALARI:\n{combined_chunks}\n")
            
        retrieved_context = "\n=========================================\n".join(context_parts)
        
        # 3. LLM Sistem Promptu ve İstek Yapılandırması
        system_instruction = (
            "Sen bir Systematic Literature Review (SLR) otomasyon ajanısın. Görevin, sana sunulan makale parçalarını (bağlamı) "
            "inceleyerek kullanıcının araştırma sorusuna yanıt veren sentezlenmiş bir rapor ve teknik bir karşılaştırma matrisi (tablo) oluşturmaktır."
        )
        
        prompt = f"""
        KULLANICI ARAŞTIRMA SORUSU:
        {user_analytical_query}
        
        SAĞLANAN BİLİMSEL BAĞLAM (DÖKÜMAN PARÇALARI):
        {retrieved_context}
        
        RAPORLAMA VE TABLO KURALLARI:
        1. "synthesis_report" alanında, dökümanlar arasındaki ortak noktaları, çelişkileri ve literatürdeki boşlukları (research gaps) sentezle. Metin içindeki her iddiayı ilgili çalışmaya atıf yaparak destekle (Örn: [Yazar, Yıl] veya DOI).
        2. "matrix" alanında, her çalışmayı temsil eden satırları ekle. Tabloda kullanıcının sorusuna doğrudan yanıt veren spesifik değişkenleri doldur (Atıf, Uygulama Senaryosu, Tehdit Modeli, Güvenlik Mekanizması).
        3. Sadece sağlanan bağlamdaki verileri kullan. Eğer bir çalışmada talep edilen detay yoksa hücreye "Belirtilmemiş" yaz. Halüsinasyon kesinlikle yasaktır.
        
        Yanıtı tanımlanan JSON şemasına tam uygun şekilde üret.
        """
        
        try:
            # Pydantic şemasıyla güvenli JSON çıktısı üret
            # Academic sentezler için gemini-2.5-pro modelini tercih et
            synthesis_data: SynthesisOutput = self.llm_service.generate_structured(
                prompt=prompt,
                schema=SynthesisOutput,
                system_instruction=system_instruction,
                model_name="gemini-2.5-pro",
                temperature=0.1
            )
            
            # Pydantic verisinden kusursuz ve kırılmaz Markdown çıktısını oluştur
            markdown_output = self._render_markdown(synthesis_data)
            logger.info("Karşılaştırmalı sentez raporu ve matrisi başarıyla oluşturuldu.")
            return markdown_output
            
        except Exception as e:
            logger.error(f"Sentez raporu üretilirken hata: {e}. gemini-2.5-flash ile tekrar deneniyor...")
            try:
                # Flash ile tekrar dene
                synthesis_data = self.llm_service.generate_structured(
                    prompt=prompt,
                    schema=SynthesisOutput,
                    system_instruction=system_instruction,
                    model_name="gemini-2.5-flash",
                    temperature=0.1
                )
                return self._render_markdown(synthesis_data)
            except Exception as ex:
                logger.error(f"Flash ile de sentez üretilemedi: {ex}")
                return f"Sentez raporu üretilirken teknik bir hata oluştu: {str(ex)}"

    def _render_markdown(self, data: SynthesisOutput) -> str:
        """Pydantic modelindeki verileri şık ve standart Markdown formatına dönüştürür."""
        lines = []
        
        # 1. Bölüm: Analitik Sentez Raporu
        lines.append("# 1. Analitik Sentez Raporu\n")
        lines.append(data.synthesis_report)
        lines.append("\n---\n")
        
        # 2. Bölüm: Karşılaştırmalı Literatür Matrisi Tablosu
        lines.append("# 2. Karşılaştırmalı Literatür Matrisi\n")
        
        # Markdown Tablo Başlıkları
        lines.append("| Çalışma / Atıf | Uygulama Senaryosu | Tehdit Modeli | Güvenlik Mekanizması / Önlem |")
        lines.append("| :--- | :--- | :--- | :--- |")
        
        # Satırlar
        for row in data.matrix:
            lines.append(f"| {row.citation} | {row.scenario} | {row.threat_model} | {row.security_mechanism} |")
            
        return "\n".join(lines)
