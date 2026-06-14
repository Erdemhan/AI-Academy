import logging
import json
import math
import sqlite3
import contextlib
from pathlib import Path
from typing import List, Dict, Any, Optional

from src.config import VECTOR_DB_PATH
from src.services.llm_service import LLMService

logger = logging.getLogger("SLR_App.VectorStore")

class LocalCollection:
    """ChromaDB koleksiyon nesnesini taklit eden pure-Python sınıfı."""
    def __init__(self, manager):
        self.manager = manager
        
    def get(self, where: Dict[str, Any] = None) -> Dict[str, Any]:
        """ChromaDB'nin get() metodunu taklit eder. Metadata bazlı filtreleme yapar."""
        workspace_name = self.manager.collection_name
        
        try:
            with self.manager._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM workspaces WHERE name = ?", (workspace_name,))
                row = cursor.fetchone()
                if not row:
                    return {"ids": [], "documents": [], "metadatas": []}
                workspace_id = row[0]
                
                cursor.execute("""
                    SELECT id, content, doi, title, authors, year, chunk_index 
                    FROM chunks 
                    WHERE workspace_id = ?
                """, (workspace_id,))
                rows = cursor.fetchall()
        except Exception as e:
            logger.error(f"LocalCollection get() veritabanı okuma hatası: {e}")
            return {"ids": [], "documents": [], "metadatas": []}
            
        filtered_ids = []
        filtered_documents = []
        filtered_metadatas = []
        
        for r in rows:
            c_id, content, doi, title, authors, year, chunk_index = r
            meta = {
                "doi": doi,
                "title": title,
                "authors": authors,
                "year": year,
                "chunk_index": chunk_index
            }
            
            match = True
            if where:
                for key, val in where.items():
                    if meta.get(key) != val:
                        match = False
                        break
            if match:
                filtered_ids.append(c_id)
                filtered_documents.append(content)
                filtered_metadatas.append(meta)
                
        return {
            "ids": filtered_ids,
            "documents": filtered_documents,
            "metadatas": filtered_metadatas
        }

class VectorStoreManager:
    """Safe, pure-Python local vector database backed by SQLite to prevent binary/DLL crashes on Windows."""
    
    def __init__(self, llm_service: LLMService, db_path: str = VECTOR_DB_PATH):
        self.llm_service = llm_service
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path = self.db_path / "slr_app.db"
        
        # Streamlit'in doğrudan eriştiği collection nesnesini taklit et
        self.collection = LocalCollection(self)
        
        # Veritabanını oluştur ve tabloları hazırla
        self._init_db()
        
        # Son aktif çalışma alanını veritabanından yükle
        self.collection_name = self._load_active_workspace_setting()
        
        # Eski JSON verilerini SQLite'a taşı/migrasyon yap
        self._migrate_old_json_data()
        
        logger.info(f"Yerel SQLite Vektör Veritabanı başlatıldı. Aktif Veritabanı: {self.sqlite_db_path}")

    @contextlib.contextmanager
    def _db_session(self):
        """SQLite veritabanı bağlantısı oluşturur, transaction yönetir ve bağlantıyı kapatır."""
        conn = sqlite3.connect(self.sqlite_db_path, timeout=30.0)
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        """SQLite veritabanı tablolarını ilklendirir."""
        with self._db_session() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS workspaces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT NOT NULL,
                    workspace_id INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    doi TEXT,
                    title TEXT,
                    authors TEXT,
                    year TEXT,
                    chunk_index INTEGER,
                    PRIMARY KEY (id, workspace_id),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS search_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id INTEGER NOT NULL,
                    query TEXT NOT NULL,
                    user_topic TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    title_scored_results TEXT NOT NULL,
                    abstract_scored_results TEXT NOT NULL,
                    UNIQUE(workspace_id, query),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                )
            """)
            conn.execute("INSERT OR IGNORE INTO workspaces (name) VALUES (?)", ("Varsayılan Çalışma Alanı",))

    def _sanitize_name(self, name: str) -> str:
        """Koleksiyon adını dosya sistemiyle uyumlu hale verir (eski JSON dosyaları için)."""
        tr_map = str.maketrans("ıışşççğğüüööIIŞŞÇÇĞĞÜÜÖÖ", "iissccgguuooIISSCCGGUUOO")
        name_trans = name.translate(tr_map)
        
        import re
        sanitized = re.sub(r'[^a-zA-Z0-9_\-]', '_', name_trans.lower())
        return sanitized if sanitized else "varsayilan"

    def _migrate_old_json_data(self):
        """Eski JSON verilerini SQLite veritabanına otomatik taşır."""
        # 1. Eski local_vector_store.json dosyası varsa col_varsayilan_calisma_alani.json olarak kopyala/taşı
        old_db = self.db_path / "local_vector_store.json"
        target_default_file = self.db_path / "col_varsayilan_calisma_alani.json"
        if old_db.exists() and not target_default_file.exists():
            try:
                import shutil
                shutil.copy(old_db, target_default_file)
                logger.info("Eski local_vector_store.json dosyası col_varsayilan_calisma_alani.json olarak kopyalandı.")
            except Exception as e:
                logger.error(f"Eski local_vector_store.json kopyalanırken hata: {e}")

        # 2. Manifest dosyasını oku
        manifest_file = self.db_path / "collections_manifest.json"
        manifest = {}
        if manifest_file.exists():
            try:
                with open(manifest_file, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception as e:
                logger.error(f"Eski manifest dosyası okunurken hata: {e}")

        # 3. col_*.json dosyalarını tarayıp SQLite'a aktar
        json_files = list(self.db_path.glob("col_*.json"))
        if not json_files:
            return

        logger.info(f"{len(json_files)} adet eski JSON verisi tespit edildi. SQLite veritabanına taşınıyor...")
        
        try:
            with self._db_session() as conn:
                for p in json_files:
                    sanitized = p.stem.replace("col_", "")
                    original_name = manifest.get(sanitized, None)
                    if not original_name:
                        if sanitized == "varsayilan_calisma_alani":
                            original_name = "Varsayılan Çalışma Alanı"
                        else:
                            original_name = sanitized.replace("_", " ").title()

                    logger.info(f"Yükleniyor: '{original_name}' -> SQLite")
                    
                    try:
                        with open(p, "r", encoding="utf-8") as f:
                            content = json.load(f)
                    except Exception as e:
                        logger.error(f"JSON dosyası okunamadı ({p.name}): {e}")
                        continue

                    # Çalışma alanını ekle veya getir
                    cursor = conn.cursor()
                    cursor.execute("INSERT OR IGNORE INTO workspaces (name) VALUES (?)", (original_name,))
                    cursor.execute("SELECT id FROM workspaces WHERE name = ?", (original_name,))
                    workspace_id = cursor.fetchone()[0]

                    chunks = []
                    sessions = []
                    if isinstance(content, list):
                        chunks = content
                    elif isinstance(content, dict):
                        chunks = content.get("chunks", [])
                        sessions = content.get("search_sessions", [])

                    # Chunk'ları ekle
                    for chunk in chunks:
                        meta = chunk.get("metadata", {})
                        conn.execute("""
                            INSERT OR IGNORE INTO chunks 
                            (id, workspace_id, content, embedding, doi, title, authors, year, chunk_index)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            chunk.get("id"),
                            workspace_id,
                            chunk.get("content"),
                            json.dumps(chunk.get("embedding", [])),
                            meta.get("doi", ""),
                            meta.get("title", ""),
                            meta.get("authors", ""),
                            meta.get("year", ""),
                            meta.get("chunk_index", 0)
                        ))

                    # Seansları ekle
                    for sess in sessions:
                        conn.execute("""
                            INSERT OR IGNORE INTO search_sessions
                            (workspace_id, query, user_topic, timestamp, title_scored_results, abstract_scored_results)
                            VALUES (?, ?, ?, ?, ?, ?)
                        """, (
                            workspace_id,
                            sess.get("query"),
                            sess.get("user_topic", ""),
                            sess.get("timestamp", ""),
                            json.dumps(sess.get("title_scored_results", [])),
                            json.dumps(sess.get("abstract_scored_results", []))
                        ))
                
            # Dosyaları .bak olarak yedekle (tekrar göç edilmesini önle)
            for p in json_files:
                try:
                    p.rename(p.with_suffix(".json.bak"))
                except Exception as e:
                    logger.error(f"JSON dosyası yedeklenemedi ({p.name}): {e}")
                    
            if manifest_file.exists():
                try:
                    manifest_file.rename(manifest_file.with_suffix(".json.bak"))
                except Exception as e:
                    logger.error(f"Manifest yedeklenemedi: {e}")
                    
            if old_db.exists():
                try:
                    old_db.rename(old_db.with_suffix(".json.bak"))
                except Exception as e:
                    logger.error(f"local_vector_store yedeklenemedi: {e}")

            logger.info("Tüm eski veriler başarıyla SQLite veritabanına aktarıldı ve yedeklendi.")

        except Exception as e:
            logger.error(f"Veri göçü sırasında genel hata: {e}")

    def _load_active_workspace_setting(self) -> str:
        """Veritabanından son aktif çalışma alanını yükler."""
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT value FROM app_settings WHERE key = ?", ("active_workspace",))
                row = cursor.fetchone()
                if row:
                    workspace_name = row[0]
                    # Çalışma alanının mevcut olduğunu doğrula
                    cursor.execute("SELECT id FROM workspaces WHERE name = ?", (workspace_name,))
                    if cursor.fetchone():
                        return workspace_name
        except Exception as e:
            logger.error(f"Son aktif çalışma alanı yüklenirken hata: {e}")
        return "Varsayılan Çalışma Alanı"

    def set_active_collection(self, original_name: str):
        """Aktif çalışma alanını (koleksiyonu) değiştirir."""
        self.collection_name = original_name
        
        with self._db_session() as conn:
            conn.execute("INSERT OR IGNORE INTO workspaces (name) VALUES (?)", (original_name,))
            conn.execute("""
                INSERT OR REPLACE INTO app_settings (key, value)
                VALUES (?, ?)
            """, ("active_workspace", original_name))
            
        logger.info(f"Aktif koleksiyon değiştirildi: '{original_name}'")

    def list_collections(self) -> List[str]:
        """Sistemdeki tüm koleksiyonların listesini döner."""
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM workspaces")
                existing = [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Koleksiyonlar listelenirken hata: {e}")
            existing = []
            
        if "Varsayılan Çalışma Alanı" not in existing:
            existing.append("Varsayılan Çalışma Alanı")
            with self._db_session() as conn:
                conn.execute("INSERT OR IGNORE INTO workspaces (name) VALUES (?)", ("Varsayılan Çalışma Alanı",))
                
        return sorted(list(set(existing)))

    def delete_collection(self, original_name: str) -> bool:
        """Koleksiyonu ve ilişkili tüm verileri veritabanından siler."""
        deleted = False
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM workspaces WHERE name = ?", (original_name,))
                row = cursor.fetchone()
                if row:
                    workspace_id = row[0]
                    conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
                    deleted = True
                    logger.info(f"Koleksiyon veritabanından silindi: '{original_name}'")
        except Exception as e:
            logger.error(f"Koleksiyon silinirken hata: {e}")
            return False
                
        # Eğer aktif koleksiyon silindiyse varsayılana dön
        if self.collection_name == original_name:
            self.set_active_collection("Varsayılan Çalışma Alanı")
            
        return deleted

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> bool:
        """Metin parçalarını (chunks) Gemini ile vektörleştirerek yerel SQLite veritabanına ekler."""
        if not chunks:
            logger.warning("Eklenecek chunk bulunamadı.")
            return False
            
        try:
            texts_to_embed = [chunk["content"] for chunk in chunks]
            
            # Gemini API üzerinden embedding vektörlerini al
            embeddings = self.llm_service.get_embeddings(texts_to_embed)
            
            workspace_name = self.collection_name
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM workspaces WHERE name = ?", (workspace_name,))
                row = cursor.fetchone()
                if not row:
                    cursor.execute("INSERT INTO workspaces (name) VALUES (?)", (workspace_name,))
                    workspace_id = cursor.lastrowid
                else:
                    workspace_id = row[0]
                
                for idx, chunk in enumerate(chunks):
                    meta = chunk["metadata"]
                    chunk_id = meta["chunk_id"]
                    
                    conn.execute("""
                        INSERT OR REPLACE INTO chunks 
                        (id, workspace_id, content, embedding, doi, title, authors, year, chunk_index)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        chunk_id,
                        workspace_id,
                        chunk["content"],
                        json.dumps(embeddings[idx]),
                        str(meta.get("doi", "")),
                        str(meta.get("title", "")),
                        str(meta.get("authors", "")),
                        str(meta.get("year", "")),
                        int(meta.get("chunk_index", 0))
                    ))
                
            logger.info(f"{len(chunks)} adet chunk başarıyla vektörleştirildi ve SQLite veritabanına eklendi.")
            return True
            
        except Exception as e:
            logger.error(f"SQLite veritabanına ekleme hatası: {e}")
            return False

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """İki vektör arasındaki Cosine benzerliğini hesaplar."""
        dot_product = sum(a * b for a, b in zip(v1, v2))
        norm_a = math.sqrt(sum(a * a for a in v1))
        norm_b = math.sqrt(sum(b * b for b in v2))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def search_similar(self, query: str, k: int = 20) -> List[Dict[str, Any]]:
        """Kullanıcı sorgusuna en benzer k adet metin parçasını çeker."""
        logger.info(f"'{query}' sorgusu için yerel vektör tabanında arama yapılıyor (k={k})...")
        
        try:
            # Sorguyu vektörleştir
            query_embeddings = self.llm_service.get_embeddings([query])
            query_vector = query_embeddings[0]
            
            workspace_name = self.collection_name
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM workspaces WHERE name = ?", (workspace_name,))
                row = cursor.fetchone()
                if not row:
                    return []
                workspace_id = row[0]
                
                # Fetch chunks in workspace with embeddings
                cursor.execute("""
                    SELECT id, content, embedding, doi, title, authors, year, chunk_index 
                    FROM chunks 
                    WHERE workspace_id = ?
                """, (workspace_id,))
                rows = cursor.fetchall()
                
            if not rows:
                return []
                
            scored_results = []
            for r in rows:
                c_id, content, emb_str, doi, title, authors, year, chunk_index = r
                emb = json.loads(emb_str)
                score = self._cosine_similarity(query_vector, emb)
                
                meta = {
                    "doi": doi,
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "chunk_index": chunk_index
                }
                
                scored_results.append({
                    "id": c_id,
                    "content": content,
                    "metadata": meta,
                    "score": score
                })
                
            # Skora göre büyükten küçüğe sırala ve ilk k adetini dön
            scored_results.sort(key=lambda x: x["score"], reverse=True)
            formatted_results = scored_results[:k]
            
            logger.info(f"Vektör aramasından {len(formatted_results)} sonuç döndü.")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Vektör veritabanı arama hatası: {e}")
            return []

    def get_all_document_dois(self) -> List[str]:
        """Veritabanında kayıtlı tüm benzersiz DOI numaralarını döner."""
        workspace_name = self.collection_name
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT DISTINCT doi 
                    FROM chunks 
                    WHERE workspace_id = (SELECT id FROM workspaces WHERE name = ?) AND doi != ''
                """, (workspace_name,))
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            logger.error(f"Kayıtlı DOI listesi alınırken hata: {e}")
            return []

    def get_all_documents_metadata(self) -> List[Dict[str, Any]]:
        """Veritabanında kayıtlı benzersiz makalelerin metadata bilgilerini döner."""
        workspace_name = self.collection_name
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT doi, title, year, authors 
                    FROM chunks 
                    WHERE workspace_id = (SELECT id FROM workspaces WHERE name = ?)
                """, (workspace_name,))
                rows = cursor.fetchall()
                
            seen_dois = set()
            docs = []
            for r in rows:
                doi, title, year, authors = r
                if doi not in seen_dois:
                    seen_dois.add(doi)
                    docs.append({
                        "doi": doi,
                        "title": title,
                        "year": year,
                        "authors": authors
                    })
            return docs
        except Exception as e:
            logger.error(f"Kayıtlı makale listesi alınırken hata: {e}")
            return []

    def reset_database(self) -> bool:
        """Koleksiyondaki tüm kayıtları siler."""
        workspace_name = self.collection_name
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM workspaces WHERE name = ?", (workspace_name,))
                row = cursor.fetchone()
                if row:
                    workspace_id = row[0]
                    conn.execute("DELETE FROM chunks WHERE workspace_id = ?", (workspace_id,))
                    conn.execute("DELETE FROM search_sessions WHERE workspace_id = ?", (workspace_id,))
            logger.info("Vektör veritabanı başarıyla sıfırlandı.")
            return True
        except Exception as e:
            logger.error(f"Veritabanı sıfırlama hatası: {e}")
            return False

    def save_search_session(self, query: str, user_topic: str, title_scored_results: List[Dict[str, Any]], abstract_scored_results: List[Dict[str, Any]]) -> bool:
        """Arama sorgusunu ve değerlendirme sonuçlarını SQLite veritabanına kaydeder/günceller."""
        workspace_name = self.collection_name
        try:
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM workspaces WHERE name = ?", (workspace_name,))
                row = cursor.fetchone()
                if not row:
                    cursor.execute("INSERT INTO workspaces (name) VALUES (?)", (workspace_name,))
                    workspace_id = cursor.lastrowid
                else:
                    workspace_id = row[0]
                
                conn.execute("""
                    INSERT OR REPLACE INTO search_sessions
                    (workspace_id, query, user_topic, timestamp, title_scored_results, abstract_scored_results)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    workspace_id,
                    query,
                    user_topic,
                    timestamp,
                    json.dumps(title_scored_results),
                    json.dumps(abstract_scored_results)
                ))
            logger.info(f"Arama oturumu kaydedildi/güncellendi: '{query}'")
            return True
        except Exception as e:
            logger.error(f"Arama oturumu kaydedilirken hata: {e}")
            return False

    def get_search_sessions(self) -> List[Dict[str, Any]]:
        """Kayıtlı tüm geçmiş arama oturumlarını döner."""
        workspace_name = self.collection_name
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT query, user_topic, timestamp, title_scored_results, abstract_scored_results
                    FROM search_sessions
                    WHERE workspace_id = (SELECT id FROM workspaces WHERE name = ?)
                    ORDER BY id ASC
                """, (workspace_name,))
                rows = cursor.fetchall()
                
            sessions = []
            for r in rows:
                query, user_topic, timestamp, title_scored_str, abstract_scored_str = r
                sessions.append({
                    "query": query,
                    "user_topic": user_topic,
                    "timestamp": timestamp,
                    "title_scored_results": json.loads(title_scored_str),
                    "abstract_scored_results": json.loads(abstract_scored_str)
                })
            return sessions
        except Exception as e:
            logger.error(f"Arama geçmişi çekilirken hata: {e}")
            return []

    def delete_search_session(self, query: str) -> bool:
        """Verilen arama sorgusu geçmişini siler."""
        workspace_name = self.collection_name
        try:
            with self._db_session() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM workspaces WHERE name = ?", (workspace_name,))
                row = cursor.fetchone()
                if row:
                    workspace_id = row[0]
                    cursor.execute("DELETE FROM search_sessions WHERE workspace_id = ? AND query = ?", (workspace_id, query))
                    if cursor.rowcount > 0:
                        logger.info(f"Arama oturumu silindi: '{query}'")
                        return True
            return False
        except Exception as e:
            logger.error(f"Arama oturumu silinirken hata: {e}")
            return False
