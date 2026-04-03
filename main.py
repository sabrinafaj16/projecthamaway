import cv2
import serial
import time
import threading
from roboflow import Roboflow

# --- 1. INISIALISASI ---
rf = Roboflow(api_key="QVn0coWKWR6cIrkFvKDW")
project = rf.workspace("cabinaas-workspace").project("anggur-baik-dan-busuk-tgn9y-gocrh")
model = project.version(1).model

# Konfigurasi Serial
SERIAL_PORT = 'COM6' 
try:
    esp_serial = serial.Serial(SERIAL_PORT, 115200, timeout=0.1)
    print(f"Terhubung ke ESP8266")
except:
    print("Gagal Serial. Berjalan tanpa ESP.")
    esp_serial = None

# Variabel Global untuk Threading
latest_frame = None
predictions = []
is_processing = False

# --- 2. FUNGSI KHUSUS AI (DIJALANKAN DI BELAKANG) ---
def ai_inference_thread():
    global latest_frame, predictions, is_processing
    while True:
        if latest_frame is not None and not is_processing:
            is_processing = True
            try:
                # Resize gambar lebih kecil agar upload ke Roboflow lebih cepat
                small_frame = cv2.resize(latest_frame, (416, 416))
                cv2.imwrite("send.jpg", small_frame)
                
                # Inference
                results = model.predict("send.jpg", confidence=60).json()
                predictions = results.get('predictions', [])
                
                # Cek jika ada yang busuk
                # Di dalam fungsi ai_inference_thread
                for pred in predictions:
                     if pred['class'] == "busuk":
                        print(">>> MENGIRIM PERINTAH SERVO_ON KE SERIAL") # Tambahkan ini
                        if esp_serial:
                            esp_serial.write("SERVO_ON\n".encode('utf-8'))
                            esp_serial.flush()
                        break
            except Exception as e:
                print(f"AI Error: {e}")
            
            is_processing = False
        time.sleep(0.1) # Beri nafas agar CPU tidak 100%

# Jalankan Thread AI
t = threading.Thread(target=ai_inference_thread, daemon=True)
t.start()

# --- 3. LOOP UTAMA KAMERA (LANCAR / HIGH FPS) ---
cap = cv2.VideoCapture(0)
# Set resolusi kamera agar tidak terlalu berat (opsional)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Kirim frame terbaru ke Thread AI
    latest_frame = frame.copy()

    # Gambar kotak prediksi (jika ada hasil dari thread AI)
    for pred in predictions:
        x, y, w, h = int(pred['x']), int(pred['y']), int(pred['width']), int(pred['height'])
        color = (0, 0, 255) if pred['class'] == "busuk" else (0, 255, 0)
        
        cv2.rectangle(frame, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), color, 2)
        cv2.putText(frame, f"{pred['class']} {pred['confidence']:.2f}", 
                    (int(x-w/2), int(y-h/2)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Tampilkan FPS sederhana untuk monitoring
    cv2.putText(frame, "Status: System Running", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    cv2.imshow('AI SORTER - HIGH FPS', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()