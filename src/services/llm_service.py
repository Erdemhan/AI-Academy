import json
import logging
from typing import Type, TypeVar, Optional, Any
import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from pydantic import BaseModel

from src.config import GEMINI_API_KEY

logger = logging.getLogger("SLR_App.LLMService")

# Pydantic Model Tipi
T = TypeVar("T", bound=BaseModel)

class LLMService:
    """Google Gemini API ile etkileşimi yöneten servis sınıfı."""
    
    def __init__(self, api_key: str = GEMINI_API_KEY):
        self.api_key = api_key
        if self.api_key:
            genai.configure(api_key=self.api_key)
            logger.info("Gemini API başarıyla yapılandırıldı.")
        else:
            logger.warning("Gemini API Key bulunamadı! LLM çağrıları başarısız olacaktır.")
            
    def _get_model(self, model_name: str = "gemini-2.5-flash") -> genai.GenerativeModel:
        """Kullanılacak model nesnesini döner."""
        return genai.GenerativeModel(model_name)

    def generate_text(
        self, 
        prompt: str, 
        system_instruction: Optional[str] = None, 
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.2
    ) -> str:
        """Standart metin çıktısı üretir."""
        if not self.api_key:
            logger.error("Gemini API Key eksik. İstek gönderilemiyor.")
            return "Error: Gemini API Key is missing."
            
        try:
            model = genai.GenerativeModel(
                model_name,
                system_instruction=system_instruction
            )
            config = GenerationConfig(temperature=temperature)
            logger.info(f"Gemini API'ye metin üretimi isteği gönderiliyor ({model_name})...")
            response = model.generate_content(prompt, generation_config=config)
            return response.text
        except Exception as e:
            logger.error(f"Gemini API metin üretimi hatası: {e}")
            return f"Error during generation: {str(e)}"

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_instruction: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.1
    ) -> T:
        """Pydantic modeli kullanarak kesin yapılandırılmış JSON çıktısı üretir."""
        if not self.api_key:
            logger.error("Gemini API Key eksik. İstek gönderilemiyor.")
            raise ValueError("Gemini API Key is missing.")
            
        try:
            model = genai.GenerativeModel(
                model_name,
                system_instruction=system_instruction
            )
            
            # Gemini structured outputs yapılandırması
            config = GenerationConfig(
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=schema
            )
            
            logger.info(f"Gemini API'ye yapılandırılmış çıktı isteği gönderiliyor ({model_name})...")
            response = model.generate_content(prompt, generation_config=config)
            
            # Dönen JSON metnini parse edip Pydantic modeline dönüştür
            data = json.loads(response.text)
            return schema(**data)
            
        except Exception as e:
            logger.error(f"Gemini API yapılandırılmış çıktı hatası: {e}")
            # Hata durumunda boş/default bir şema üretmeye çalış veya hatayı fırlat
            raise e

    def get_embeddings(self, texts: list[str], model_name: str = "models/gemini-embedding-2", batch_size: int = 20) -> list[list[float]]:
        """Verilen metinlerin vektör temsillerini (embedding) döner."""
        if not self.api_key:
            logger.error("Gemini API Key eksik. Embedding oluşturulamıyor.")
            raise ValueError("Gemini API Key is missing.")
            
        try:
            total_texts = len(texts)
            logger.info(f"{total_texts} adet metin parçası için embedding oluşturuluyor...")
            all_embeddings = []
            
            for i in range(0, total_texts, batch_size):
                batch = texts[i:i + batch_size]
                logger.info(f"Embedding paketi gönderiliyor: {i + 1} - {min(i + batch_size, total_texts)} / {total_texts}")
                
                result = genai.embed_content(
                    model=model_name,
                    content=batch,
                    task_type="retrieval_document"
                )
                all_embeddings.extend(result["embedding"])
                
            logger.info("Tüm embedding vektörleri başarıyla oluşturuldu.")
            return all_embeddings
        except Exception as e:
            logger.error(f"Embedding oluşturma hatası: {e}")
            raise e
