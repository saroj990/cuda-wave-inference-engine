# Official NVIDIA TensorFlow GPU container
FROM nvcr.io/nvidia/tensorflow:24.02-tf2-py3

WORKDIR /workspace

ENV PYTHONUNBUFFERED=1

# Install extra dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir kafka-python paho-mqtt psycopg2-binary

# Copy your application
COPY consumer.py .
COPY inference.py .
COPY model ./model

CMD ["python", "consumer.py"]
