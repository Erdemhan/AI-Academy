import logging
import time
import requests
from typing import List, Dict, Any, Optional
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.config import SCOPUS_API_KEY, SCOPUS_INST_TOKEN

logger = logging.getLogger("SLR_App.ScopusService")

class ScopusService:
    """Scopus Search ve Full-Text API entegrasyonu ve Mock (Sahte) veri katmanı."""
    
    def __init__(self, api_key: str = SCOPUS_API_KEY, inst_token: str = SCOPUS_INST_TOKEN):
        self.api_key = api_key
        self.inst_token = inst_token
        self.search_url = "https://api.elsevier.com/content/search/scopus"
        self.abstract_url = "https://api.elsevier.com/content/article/doi"
        
        if self.api_key:
            logger.info("Scopus API istemcisi yapılandırıldı.")
        else:
            logger.warning("Scopus API Key bulunamadı! Servis otomatik olarak MOCK (Simülasyon) modunda çalışacaktır.")

    def is_mock_mode(self) -> bool:
        """API anahtarı yoksa Mock modunun aktif olduğunu belirtir."""
        return not bool(self.api_key)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(requests.exceptions.HTTPError),
        reraise=True
    )
    def _execute_request(self, url: str, headers: Dict[str, str], params: Dict[str, Any]) -> requests.Response:
        """HTTP isteğini tenacity backoff mekanizması ile sarmalayarak çalıştırır."""
        logger.info(f"Scopus API'ye istek gönderiliyor: {url}")
        response = requests.get(url, headers=headers, params=params, timeout=15)
        
        # HTTP 429 Rate Limit durumunda özel hata fırlat ki retry mekanizması tetiklensin
        if response.status_code == 429:
            logger.warning("Scopus API Rate Limit (HTTP 429) algılandı. Yeniden denenecek...")
            response.raise_for_status()
            
        response.raise_for_status()
        return response

    def _fetch_abstract_from_openalex(self, doi: str) -> str:
        """OpenAlex API'sini kullanarak DOI üzerinden makale abstract'ını çeker."""
        if not doi:
            return ""
        try:
            logger.info(f"OpenAlex üzerinden abstract çekiliyor. DOI: {doi}")
            url = f"https://api.openalex.org/works/https://doi.org/{doi}"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                index = data.get("abstract_inverted_index")
                if index:
                    abstract_words = {}
                    for word, positions in index.items():
                        for pos in positions:
                            abstract_words[pos] = word
                    abstract = " ".join([abstract_words[i] for i in sorted(abstract_words.keys())])
                    logger.info(f"OpenAlex abstract başarıyla alındı ({len(abstract)} karakter).")
                    return abstract
            logger.warning(f"OpenAlex abstract bulamadı veya hata oluştu (Status: {response.status_code}).")
            return ""
        except Exception as e:
            logger.error(f"OpenAlex abstract çekme hatası: {e}")
            return ""

    def search_articles(self, query: str, count: int = 10) -> List[Dict[str, Any]]:
        """Scopus Search API ile makale taraması yapar veya mock veri döner."""
        # Clean query: replace newlines, carriage returns, and multiple spaces with a single space
        query_clean = " ".join(query.replace("\r", " ").replace("\n", " ").split())
        
        if self.is_mock_mode():
            logger.info("Mock Modu Aktif: Simüle edilmiş akademik sonuçlar dönüyor...")
            return self._get_mock_search_results(query_clean, count)
            
        headers = {
            "X-ELS-APIKey": self.api_key,
            "Accept": "application/json"
        }
        if self.inst_token:
            headers["X-ELS-Insttoken"] = self.inst_token
            
        results = []
        start = 0
        batch_size = 25
        
        try:
            while start < count:
                current_count = min(batch_size, count - start)
                params = {
                    "query": query_clean,
                    "count": current_count,
                    "start": start,
                    "sort": "-coverDate",  # Tarihe göre azalan (en yeni önce)
                    "field": "dc:title,dc:creator,prism:coverDate,prism:doi,description"
                }
                
                response = self._execute_request(self.search_url, headers, params)
                data = response.json()
                
                entries = data.get("search-results", {}).get("entry", [])
                if not entries:
                    logger.info(f"Scopus aramasında başka sonuç kalmadı (start={start}).")
                    break
                
                for entry in entries:
                    # Boş sonuç seti veya hata kontrolü
                    if "error" in entry:
                        logger.warning(f"Scopus aramasında hata veya boş sonuç döndü: {entry.get('error')}")
                        continue
                        
                    # Scopus API'den dönen alanları normalize et
                    title = entry.get("dc:title", "No Title")
                    creator = entry.get("dc:creator", "Unknown")
                    cover_date = entry.get("prism:coverDate", "Unknown Date")
                    doi = entry.get("prism:doi", "")
                    abstract = entry.get("description", "") # Bazı kayıtlarda None veya boş olabilir
                    
                    # Eğer abstract boş geldiyse ve DOI mevcutsa OpenAlex üzerinden çekmeyi dene
                    if (not abstract or not abstract.strip()) and doi:
                        abstract = self._fetch_abstract_from_openalex(doi)
                    
                    results.append({
                        "title": title,
                        "authors": creator,
                        "year": cover_date.split("-")[0] if "-" in cover_date else cover_date,
                        "doi": doi,
                        "abstract": abstract if abstract else ""
                    })
                
                # Toplam sonuç sayısını kontrol et
                total_results_str = data.get("search-results", {}).get("opensearch:totalResults", "0")
                try:
                    total_results = int(total_results_str)
                except ValueError:
                    total_results = 0
                
                logger.info(f"Scopus aramasında ilerleme: {len(results)}/{min(count, total_results)} makale çekildi.")
                
                if len(entries) < current_count or len(results) >= total_results:
                    break
                    
                start += len(entries)
                # API limitlerine çarpmamak için kısa bir bekleme ekleyelim
                time.sleep(0.2)
            
            logger.info(f"Scopus aramasından toplam {len(results)} adet makale başarıyla çekildi.")
            return results[:count]
            
        except Exception as e:
            logger.error(f"Scopus Search API hatası: {e}. Mock moduna geçiş yapılıyor...")
            return self._get_mock_search_results(query_clean, count)

    def download_fulltext_text(self, doi: str) -> Optional[str]:
        """DOI kullanarak Scopus Full-Text API'den makale metnini çekmeye çalışır."""
        if doi.startswith("10.mock/"):
            logger.info(f"Mock DOI algılandı. '{doi}' için test amaçlı tam metin üretiliyor.")
            return self._get_mock_fulltext(doi)
        elif self.is_mock_mode():
            logger.info(f"Mock Modu Aktif: DOI {doi} için sahte makale tam metni üretiliyor.")
            return self._get_mock_fulltext(doi)
            
        url = f"{self.abstract_url}/{doi}"
        headers = {
            "X-ELS-APIKey": self.api_key,
            "Accept": "text/plain" # Düz metin olarak tam metni çekmeye çalış
        }
        if self.inst_token:
            headers["X-ELS-Insttoken"] = self.inst_token
            
        try:
            logger.info(f"DOI {doi} için Scopus Full-Text API sorgulanıyor...")
            response = requests.get(url, headers=headers, timeout=20)
            if response.status_code == 200:
                logger.info(f"DOI {doi} tam metni Scopus API'den düz metin olarak başarıyla indirildi.")
                return response.text
            else:
                logger.warning(f"Scopus Full-Text API {response.status_code} kodu döndü (Kurumsal erişim yok veya makale bulunamadı).")
                return None
        except Exception as e:
            logger.error(f"Scopus Full-Text indirme hatası: {e}")
            return None

    def _get_mock_search_results(self, query: str, count: int) -> List[Dict[str, Any]]:
        """Arama konusuyla alakalı gerçekçi sahte makale listesi üretir."""
        # UAV-IoT, Blockchain, AI, Deep Learning gibi popüler konulara göre zenginleştirilmiş mock veri havuzu
        mock_pool = [
            {
                "title": "Secure UAV-IoT Data Collection Using Lightweight Cryptography and Blockchain",
                "authors": "Zhang, Y.",
                "year": "2025",
                "doi": "10.mock/uav-iot-secure-2025",
                "abstract": "Unmanned Aerial Vehicles (UAVs) are increasingly deployed in Internet of Things (IoT) scenarios for efficient data collection. However, UAV-IoT networks suffer from severe security threats due to open wireless channels and constrained device resources. This paper proposes a secure data collection framework that integrates lightweight elliptic curve cryptography with a decentralized consortium blockchain. We present a novel threat model that includes eavesdropping, active spoofing, and physical UAV compromise. Our evaluation demonstrates that the proposed security mechanism resists common network threats while maintaining low computing overhead and high packet delivery ratio compared to existing standards."
            },
            {
                "title": "Deep Reinforcement Learning for Dynamic Resource Allocation in UAV-Assisted IoT Networks",
                "authors": "Al-Mutairi, A.",
                "year": "2024",
                "doi": "10.mock/uav-drl-resources-2024",
                "abstract": "This work addresses the problem of dynamic resource allocation and trajectory planning for UAVs acting as aerial base stations for ground IoT sensors. Due to battery limitations and varying channel conditions, classical optimization methods fail to scale in real-time environments. We propose a deep reinforcement learning (DRL) algorithm based on Deep Q-Networks (DQN) to jointly optimize UAV speed, battery depletion, and sensor transmission power. Experimental results indicate that our DRL agent successfully maximizes network throughput and extends the lifetime of resource-constrained IoT nodes by 35% without requiring prior knowledge of sensor distributions."
            },
            {
                "title": "A Systematic Review of Threat Models and Cryptographic Countermeasures in UAV Communication",
                "authors": "Smith, J.",
                "year": "2023",
                "doi": "10.mock/uav-threat-review-2023",
                "abstract": "With the rapid commercialization of drones, securing UAV communication links has become paramount. This paper presents a systematic literature review on threat models targeting UAV systems, classifying them into physical, link, and application layer attacks. We detail common threat models such as Sybil attacks, GPS spoofing, and Jamming. Furthermore, we analyze existing cryptographic countermeasures, specifically focusing on lightweight symmetric ciphers and physical layer security (PLS). Finally, we highlight significant research gaps in current UAV standards, particularly the lack of robust multi-UAV coordination security protocol implementations."
            },
            {
                "title": "Edge-Computing Enabled Intrusion Detection System for Drone-in-the-Loop Smart Agriculture",
                "authors": "Chen, L.",
                "year": "2025",
                "doi": "10.mock/uav-edge-ids-2025",
                "abstract": "Smart agriculture relies heavily on drones for crop monitoring and telemetry data collection. However, malicious nodes can easily spoof sensor data to disrupt agricultural operations. To mitigate this risk, we design an Edge-Computing Enabled Intrusion Detection System (IDS) deployed directly on edge gateways. The system leverages lightweight autoencoder networks to analyze anomalous patterns in UAV telemetry and sensor data streams. The proposed IDS achieves a 98.4% detection rate for data injection attacks, showing that edge-based anomaly detection is viable for real-time security verification in agriculture."
            },
            {
                "title": "Federated Learning for Privacy-Preserving Collaborative Drone Sensing",
                "authors": "Petrov, I.",
                "year": "2024",
                "doi": "10.mock/uav-federated-privacy-2024",
                "abstract": "Collaborative drone sensing allows multiple operators to build shared classification models without centralizing raw image data. Privacy concerns, however, prevent data sharing across competitive organizations. This study proposes a federated learning (FL) approach for UAV-assisted smart city surveillance. UAVs perform local training on edge nodes, uploading only model gradients to a secure server. To prevent gradient leakage, we integrate differential privacy. Our findings confirm that privacy-preserving federated drone sensing provides competitive classification accuracy with minimal communication overhead."
            }
        ]
        
        # Query kelimelerine göre alaka içerenleri önceliklendir (basit filtreleme simülasyonu)
        q = query.lower()
        matched = []
        for item in mock_pool:
            if q in item["title"].lower() or q in item["abstract"].lower():
                matched.append(item.copy())
                
        # Eğer eşleşen yoksa tüm havuzu kopyalayarak başla
        if not matched:
            matched = [item.copy() for item in mock_pool]
            
        # Eğer istenen sayı havuzdan büyükse, dinamik olarak gerçekçi makaleler üret
        if len(matched) < count:
            import random
            
            # Bazı kelimeleri sorgudan alarak anlamlı yapalım
            query_clean = query.replace("AND", "").replace("OR", "").replace("NOT", "").replace('"', '').replace('(', '').replace(')', '')
            words = [w.strip() for w in query_clean.split() if len(w.strip()) > 2]
            if not words:
                words = ["UAV-IoT", "Security", "Optimization", "RAG", "Data Collection"]
                
            templates = [
                "A Novel Framework for {kw1} and {kw2} in Multi-Agent Systems",
                "Lightweight {kw1} Countermeasures for Resource-Constrained {kw2} Nodes",
                "Deep Learning-based {kw1} Anomalies Detection in Heterogeneous {kw2} Deployments",
                "Performance Evaluation of {kw1} and {kw2} under Jamming Attacks",
                "Decentralized {kw1} using Consortium Blockchain for {kw2} Ecosystems",
                "A Survey on {kw1} Challenges and {kw2} Solutions in Modern Networks",
                "Secure and Efficient {kw1} Protocol for Real-time {kw2} Operations",
                "Optimizing {kw1} trajectories for maximized {kw2} throughput",
                "Robust {kw1} under physical and cyber threat models for {kw2} platforms",
                "An Empirical Study on {kw1} and its impact on {kw2} efficiency"
            ]
            
            author_names = ["Wang, L.", "Kim, J.", "Garcia, M.", "Singh, A.", "Müller, H.", "Taylor, R.", "Tanaka, K.", "Ferrari, G.", "Nielsen, E.", "O'Connor, S."]
            
            abstract_templates = [
                "With the proliferation of {kw2} technologies, securing the communication links between autonomous nodes has become a critical challenge. This paper presents a novel approach focusing on {kw1} to mitigate unauthorized access and jamming. We evaluate our mechanism against standard benchmark attacks, demonstrating an improvement of 25% in security resilience.",
                "Constrained hardware resources in {kw2} devices present unique challenges for applying heavy cryptographic primitives. In this study, we propose a lightweight {kw1} protocol that reduces computation latency by 40%. Simulation and experimental results show high efficiency and robustness in edge computing architectures.",
                "This article investigates the integration of machine learning and blockchain for {kw1} within {kw2} frameworks. By deploying local anomaly detection networks and recording transactions on a distributed ledger, we ensure data integrity. The proposed architecture achieves high detection rates under noise.",
                "Unmanned networks require coordinated routing and secure telemetry data flow. We explore the vulnerabilities of {kw2} networks under active interference. By developing a dynamic key distribution scheme for {kw1}, we demonstrate resilient path planning and robust threat avoidance in physical simulations.",
                "Recent advancements in {kw2} have enabled high-fidelity sensor data collection. However, privacy concerns remain a major bottleneck. We introduce a federated learning paradigm combined with differential privacy to address {kw1} concerns. Our framework guarantees high model utility with robust privacy bounds."
            ]
            
            generated_count = count - len(matched)
            for i in range(generated_count):
                kw1 = random.choice(words)
                kw2 = random.choice(words) if len(words) > 1 else "IoT Networks"
                if kw1 == kw2:
                    kw2 = "Wireless Communications"
                    
                title = random.choice(templates).format(kw1=kw1, kw2=kw2)
                authors = f"{random.choice(author_names)} & {random.choice(author_names)}"
                year = str(random.randint(2018, 2026))
                doi = f"10.mock/gen-{kw1.lower()}-{kw2.lower()}-{year}-{i}"
                abstract = random.choice(abstract_templates).format(kw1=kw1, kw2=kw2)
                
                matched.append({
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "doi": doi,
                    "abstract": abstract
                })
                
        # Tarihe göre azalan sırada sıralayalım (en yeni yıl en önce gelsin)
        matched.sort(key=lambda x: x.get("year", "0"), reverse=True)
        return matched[:count]

    def _get_mock_fulltext(self, doi: str) -> str:
        """İlgili mock DOI için detaylı akademik tam metin gövdesi döner."""
        if "uav-iot-secure-2025" in doi:
            return """
            1. INTRODUCTION
            Unmanned Aerial Vehicles (UAVs) have emerged as crucial elements in the Internet of Things (IoT) landscape, serving as mobile collectors that gather telemetry data from remote and hazardous areas. UAV-IoT data collection networks, however, face critical challenges due to their open wireless medium, making them vulnerable to malicious interference. The primary concern is protecting sensitive sensor data against unauthorized interception while keeping the cryptographic overhead within the limits of resource-constrained IoT devices.

            2. SYSTEM SCENARIO AND THREAT MODEL
            We consider a system consisting of multiple ground-level IoT sensors deployed in an agricultural zone, a mobile UAV acting as a data collector, and a cloud-based server.
            Our proposed Threat Model includes three specific vectors:
            - Threat 1: Passive Eavesdropping on the wireless link between IoT sensors and the UAV.
            - Threat 2: Active Data Injection/Spoofing where a rogue transmitter injects false sensor measurements.
            - Threat 3: Physical UAV Compromise, where a drone is captured physically and its cryptographic keys are extracted.

            3. PROPOSED SECURITY MECHANISM
            To address these threats, we implement a lightweight security mechanism:
            - Elliptic Curve Cryptography (ECC): A lightweight 160-bit key size ECC algorithm is implemented for key exchange between the IoT node and the UAV, preventing passive eavesdropping.
            - Decentralized Consortium Blockchain: Each data transaction is logged onto a private Ethereum-based consortium blockchain. Blocks are verified by a group of trusted edge gateways, mitigating data injection attacks by ensuring data immutability.
            - Physical Key Destruction: If a physical compromise is detected via onboard accelerometer anomalies, a tamper-detection circuit triggers key erasure in the secure enclave of the UAV.

            4. PERFORMANCE EVALUATION
            We evaluated the computational overhead of our ECC scheme on a Raspberry Pi Zero (representing the UAV edge node). The key generation takes only 12ms, and signature verification takes 18ms. The packet delivery ratio remains above 95% even under simulated jamming scenarios. The consortium blockchain achieves consensus in 1.2 seconds with zero forks.
            """
        elif "uav-threat-review-2023" in doi:
            return """
            1. INTRODUCTION AND SLR METHODOLOGY
            The integration of UAVs into civilian and military communication has grown exponentially. However, security protocols have not kept pace with hardware advancements. This paper presents a Systematic Literature Review (SLR) focusing on threat models and cryptographic countermeasures in UAV systems.

            2. SURVEY OF THREAT MODELS
            Based on our review of 120 papers published between 2018 and 2023, the most frequently addressed threat models are:
            - GPS Spoofing: Malicious actors transmit false GPS signals to hijack the UAV flight path.
            - Sybil Attacks: An attacker creates multiple identities to manipulate routing tables in Flying Ad-Hoc Networks (FANETs).
            - Jamming: Radio frequency noise is injected to disrupt telemetry links (Uplink/Downlink).

            3. CRYPTOGRAPHIC COUNTERMEASURES
            Existing solutions rely primarily on symmetric cryptosystems such as AES-CTR due to resource limitations on Micro Air Vehicles (MAVs). However, key distribution remains a significant vulnerability. Physical Layer Security (PLS) has emerged as an alternative, utilizing wireless channel characteristics (e.g., RSSI, CSI) to generate secret keys dynamically without public-key infrastructure.

            4. RESEARCH GAPS IDENTIFIED
            We found that 70% of current literature assumes the UAV cannot be physically captured. This is a critical research gap, as physical capture allows attackers to reverse-engineer firmware and extract static master keys. Future research should prioritize physical unclonable functions (PUFs) and post-compromise security protocols.
            """
        else:
            return f"""
            1. TITLE: Academic paper corresponding to DOI {doi}
            This is a mock full-text representation of a scientific paper downloaded from Elsevier.
            
            2. METHODOLOGY AND BACKGROUND
            In this study, we describe the application of RAG (Retrieval-Augmented Generation) systems to academic research automation.
            The methodology comprises query generation, document parsing, chunking, and embedding.
            We use a chunk size of 1000 and overlap of 200 to store documents in a vector store.
            
            3. RESULTS AND ANALYSIS
            Our results show that LLM-based abstract filtering improves manual selection speed by 80%.
            Furthermore, the Structured Summarizer provides highly uniform summaries that can be easily parsed into a comparative matrix.
            The threat model includes unauthorized database access and prompt injection.
            The security mechanism relies on strict schema enforcement and role-based access.
            """
