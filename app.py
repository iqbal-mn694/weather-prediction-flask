import json
import numpy as np
import tensorflow as tf
import paho.mqtt.client as mqtt
from flask import Flask, render_template
from flask_cors import CORS
 
#  CONFIGURATION
MQTT_BROKER    = "mqtt-dashboard.com"
MQTT_PORT      = 1883
TOPIC_REQUEST  = "tasik/weather/request"
TOPIC_RESPONSE = "tasik/weather/prediction"
 
MIN_VALS = np.array([20.0, 40.0,  0.0, 0.0], dtype=np.float32)
MAX_VALS = np.array([38.0, 100.0, 20.0, 5.0], dtype=np.float32)
VAL_RANGE = MAX_VALS - MIN_VALS 
 
#  MODEL
model = tf.keras.models.load_model('model.keras')
 
#  FLASK
app = Flask(__name__)
CORS(app)
 
@app.route('/')
def index():
    return render_template('index.html')
 
#  MQTT
def on_connect(client, userdata, flags, rc):
    print(f"[MQTT] Terhubung ke broker (rc={rc})")
    client.subscribe(TOPIC_REQUEST)
 
def on_message(client, userdata, msg):
    try:
        payload  = json.loads(msg.payload.decode())
        sequence = np.array(payload['data_sequence'], dtype=np.float32)
 
        # Normalization -> reshape → prediction
        normalized  = (sequence - MIN_VALS) / VAL_RANGE
        input_data  = normalized.reshape(1, 7, 4)
        pred_scaled = model.predict(input_data, verbose=0)[0][0]
 
        # Denormalization (inverse min-max + inverse log1p)
        pred_mm = float(np.expm1(pred_scaled * VAL_RANGE[3] + MIN_VALS[3]))
 
        result = {"prediction_mm": round(pred_mm, 2)}
        client.publish(TOPIC_RESPONSE, json.dumps(result))
        print(f"[MQTT] Prediksi terkirim: {result['prediction_mm']} mm")
 
    except Exception as e:
        print(f"[MQTT] Error on_message: {e}")
 
mqtt_client = mqtt.Client()
mqtt_client.on_connect = on_connect
mqtt_client.on_message = on_message
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
mqtt_client.loop_start()
 
#  ENTRY POINT
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
