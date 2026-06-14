FROM python:3.11-slim

# Python çıktısının tamponlanmasını engelle ve .pyc üretimini kapat
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Sistem gereksinimleri, Chromium ve Chromium-driver kurulumu
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    chromium \
    chromium-driver \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Selenium'un Chromium ve Webdriver'ı bulması için ortam değişkenleri
ENV CHROME_BIN=/usr/bin/chromium
ENV CHROMEDRIVER_PATH=/usr/bin/chromedriver

# Bağımlılıkları kopyala ve yükle
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Uygulama kodlarını kopyala
COPY . /app/

# Veri ve Log dizinlerinin oluşturulması (mount edilmezse hata vermemesi için)
RUN mkdir -p /app/data /app/logs

# Streamlit portunu dışarı aç
EXPOSE 8501

# Streamlit yapılandırmaları
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Uygulamayı başlat
CMD ["streamlit", "run", "src/main.py"]
