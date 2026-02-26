import json
import time
from datetime import datetime, timezone

from kafka import KafkaConsumer, KafkaProducer
from inference import predict

# -----------------------------
# Kafka Configuration
# -----------------------------
KAFKA_TOPIC_INPUT = "sensor_readings"
KAFKA_TOPIC_OUTPUT = "wave_predictions"
KAFKA_BROKER = "100.111.9.47:9092"

consumer = KafkaConsumer(
    KAFKA_TOPIC_INPUT,
    bootstrap_servers=[KAFKA_BROKER],
    value_deserializer=lambda x: json.loads(x.decode("utf-8")),
    group_id="wave-ai-inference-v1",
    auto_offset_reset="latest",      # real-time only
    enable_auto_commit=False,        # manual commit
    api_version=(3, 6, 0),
)

producer = KafkaProducer(
    bootstrap_servers=[KAFKA_BROKER],
    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    api_version=(3, 6, 0),
)

print("🚀 Wave AI Inference Service started. Waiting for messages...", flush=True)


# -----------------------------
# Main Processing Loop
# -----------------------------
for msg in consumer:
    data = msg.value

    try:
        sensor_type = data.get("sensorType")
        asset_type = data.get("assetType")
        device_id = int(data.get("deviceId"))

        payload_raw = data.get("payload")
        payload = (
            json.loads(payload_raw)
            if isinstance(payload_raw, str)
            else payload_raw
        )

        #samples = payload.get("samples")
        #raw_ts = payload.get("ts")
        samples = payload.get("samples") or payload.get("adc")
        raw_ts = payload.get("ts") or payload.get("ts_start")

        if not samples or len(samples) != 2000:
            print("⚠️ Invalid samples, skipping")
            consumer.commit()
            continue

        # Timestamp handling
        if isinstance(raw_ts, (int, float)):
            ts = datetime.fromtimestamp(raw_ts, tz=timezone.utc)
        elif isinstance(raw_ts, str):
            ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        else:
            ts = datetime.now(timezone.utc)

        # -----------------------------
        # Run Inference
        # -----------------------------
        start = time.perf_counter()

        class_id, label, confidence = predict(samples)

        latency_ms = (time.perf_counter() - start) * 1000

        print("=" * 60)
        print("📩 Device:", device_id)
        print("🧠 Prediction:", label)
        print("🎯 Confidence:", round(confidence, 4))
        print(f"⏱️  Inference time: {latency_ms:.2f} ms")

        # -----------------------------
        # Publish Result
        # -----------------------------
        prediction_event = {
            "deviceId": device_id,
            "sensorType": sensor_type,
            "assetType": asset_type,
            "timestamp": ts.isoformat(),
            "classId": int(class_id),
            "label": label,
            "confidence": float(confidence),
            "inferenceMs": round(latency_ms, 2),
        }

        producer.send(KAFKA_TOPIC_OUTPUT, prediction_event)
        producer.flush()

        # Commit offset only after successful publish
        consumer.commit()

        print("✅ Prediction published to wave_predictions")

    except Exception as e:
        print("❌ Error processing message:", e)
        # do NOT commit → message will retry
