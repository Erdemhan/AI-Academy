import fitz  # PyMuPDF
import logging
from typing import List, Dict, Any
from pathlib import Path

logger = logging.getLogger("SLR_App.PDFProcessor")

class PDFProcessor:
    """Akademik PDF dosyalarını okuyan, çift sütun düzenini koruyan ve metinleri parçalayan sınıf."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """PDF dosyasından çift sütun okuma sırasını bozmadan metni ayıklar."""
        logger.info(f"PDF metni ayıklanıyor: {pdf_path}")
        
        if not Path(pdf_path).exists():
            logger.error(f"PDF dosyası bulunamadı: {pdf_path}")
            return ""
            
        full_text = []
        try:
            doc = fitz.open(pdf_path)
            for page_num, page in enumerate(doc):
                # Sayfa genişliği
                page_width = page.rect.width
                mid_x = page_width / 2
                
                # Blokları koordinatları ve metniyle al
                # block tuple formatı: (x0, y0, x1, y1, "text", block_no, block_type)
                blocks = page.get_text("blocks")
                
                # Çift sütun akademikleri doğru okumak için blokları sırala:
                # Önce sol sütundakiler (x0 < mid_x) yukarıdan aşağıya,
                # Sonra sağ sütundakiler (x0 >= mid_x) yukarıdan aşağıya.
                # Uç durumlarda başlık gibi tüm sayfayı kaplayan bloklar (x0 çok küçük, x1 çok büyük) da doğru yerleştirilir.
                
                def block_sort_key(b):
                    x0, y0, x1, y1 = b[0], b[1], b[2], b[3]
                    # Eğer blok tamamen sayfa ortasından geçiyorsa (örn. Başlık) sol sütundaymış gibi davran
                    is_right_column = x0 > (mid_x - 40) and x1 > mid_x
                    return (1 if is_right_column else 0, y0)

                sorted_blocks = sorted(blocks, key=block_sort_key)
                
                page_text = []
                for b in sorted_blocks:
                    block_text = b[4].strip()
                    if block_text:
                        # Sayfa numaraları veya header/footer olabilecek tek satırlık küçük blokları filtrele
                        if len(block_text) < 15 and (block_text.isdigit() or "page" in block_text.lower()):
                            continue
                        page_text.append(block_text)
                        
                full_text.append("\n".join(page_text))
                
            logger.info(f"PDF başarıyla parse edildi. Toplam sayfa sayısı: {len(doc)}")
            return "\n\n--- PAGE BREAK ---\n\n".join(full_text)
            
        except Exception as e:
            logger.error(f"PDF ayıklama sırasında hata: {e}")
            return ""

    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Verilen metni chunk_size ve chunk_overlap değerlerine göre parçalar ve meta-verileri ekler."""
        if not text:
            return []
            
        logger.info(f"Metin parçalanıyor (chunk size: {self.chunk_size}, overlap: {self.chunk_overlap})...")
        
        chunks = []
        start = 0
        text_length = len(text)
        
        chunk_index = 0
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            
            # Kelime bütünlüğünü korumak için chunk sonunu en yakın boşluk karakterine ayarla
            if end < text_length:
                # Son 50 karakter içinde bir boşluk ara
                space_index = text.rfind(" ", end - 50, end)
                if space_index != -1:
                    end = space_index
            
            chunk_content = text[start:end].strip()
            
            if len(chunk_content) > 50:  # Çok kısa parçaları göz ardı et
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_id"] = f"{metadata.get('doi', 'unknown')}_c{chunk_index}"
                chunk_metadata["chunk_index"] = chunk_index
                
                chunks.append({
                    "content": chunk_content,
                    "metadata": chunk_metadata
                })
                chunk_index += 1
                
            # Eğer sonuna ulaştıysak döngüyü sonlandır
            if end >= text_length:
                break
                
            # Bir sonraki chunk başlangıcı
            next_start = end - self.chunk_overlap
            
            # Sonsuz döngü koruması: start ilerlemiyorsa zorla ilerlet
            if next_start <= start:
                start = end
            else:
                start = next_start
                
        logger.info(f"Metinden {len(chunks)} adet chunk oluşturuldu.")
        return chunks
