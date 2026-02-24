# ---------------------------------
# GPU ONLY - CUDA + TensorFlow
# ---------------------------------
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python 3.10 (stable with TF 2.15)
RUN apt update && \
    apt install -y python3.10 python3.10-distutils python3-pip && \
    ln -s /usr/bin/python3.10 /usr/bin/python && \
    python -m pip install --upgrade pip && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements first (better caching)
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY consumer.py .
COPY inference.py .
COPY db.py .
COPY model ./model

CMD ["python", "consumer.py"]