import cv2
import numpy as np
import tensorflow as tf
import os
import mediapipe as mp

# --- CONFIGURACIÓN DE COMPATIBILIDAD ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Importación robusta del Intérprete
try:
    from tensorflow.lite.python.interpreter import Interpreter
except ImportError:
    try:
        Interpreter = tf.lite.Interpreter
    except:
        from tensorflow.python.tflite.interpreter import Interpreter

# --- CONFIGURACIÓN DE MEDIAPIPE ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

print("🛡️ Iniciando FocusVision - UPEC...")

# --- 1. CARGA DEL MODELO TFLITE ---
try:
    model_path = "detector_conflictos_v1.tflite"
    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    print("✅ ¡MOTOR DE IA ONLINE!")
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")
    exit()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# --- 2. INICIALIZACIÓN ROBUSTA DE MEDIAPIPE (CORRECCIÓN DE RUTA) ---
try:
    # Intentamos la carga estándar
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
except Exception:
    # Si falla por el error de "path does not exist", intentamos carga mínima
    print("⚠️ Ajustando MediaPipe para compatibilidad de ruta...")
    pose = mp_pose.Pose()

# --- 3. CONFIGURACIÓN DE LA CÁMARA Y BUFFER ---
buffer_frames = []
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: No se pudo acceder a la cámara.")
    exit()

print("🚀 Cámara activada. Presiona 'q' para cerrar.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesamiento de MediaPipe
    try:
        results = pose.process(frame_rgb)
    except Exception as e:
        print(f"❌ Error durante el procesamiento: {e}")
        break

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        landmarks = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten()
        buffer_frames.append(landmarks)
    else:
        buffer_frames.append(np.zeros(99))

    if len(buffer_frames) > 30:
        buffer_frames.pop(0)

    if len(buffer_frames) == 30:
        input_data = np.expand_dims(np.array(buffer_frames, dtype=np.float32), axis=0)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])[0][0]

        color = (0, 0, 255) if prediction > 0.75 else (0, 255, 0)
        label = "ALERTA: VIOLENCIA" if prediction > 0.75 else "ESTADO: NORMAL"

        cv2.rectangle(frame, (0, 0), (450, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"{label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
        cv2.putText(frame, f"Confianza: {prediction:.2f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow('UPEC - FocusVision | Detector de Conflictos', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Sistema FocusVision cerrado correctamente.")