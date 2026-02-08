import math
import cv2
from djitellopy import tello
from time import sleep
import numpy as np
from ultralytics import YOLO
import os
import threading
import logging
import datetime
import sys

# Redirigir errores de ffmpeg (stderr) a null
sys.stderr = open(os.devnull, 'w')
logging.getLogger("djitellopy").setLevel(logging.WARNING)

# =================== CONFIGURACIÓN ===================
fSpeed = 117 / 10
interval = 0.25
dInterval = fSpeed * interval

x, y = 0, 0
points = [(x, y)]
sector_count = 0
running = True
menu_etapa = 1

def map_loop():
    while running:
        map_img = np.zeros((600, 600, 3), np.uint8)
        drawPoints(map_img, points)
        cv2.imshow("Mapa de Ruta", cv2.resize(map_img, (600, 600)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# =================== FUNCIONES ===================
def clear_console():
    os.system("cls" if os.name == "nt" else "clear")

def safe_send_rc(dx, dy, dz=0, yaw=0):
    try:
        me.send_rc_control(dx, dy, dz, yaw)
    except OSError as e:
        print(f"⛔️ Error de red al enviar comando: {e}")
        print("Verifica que la red Wi-Fi del dron siga activa.")
        me.land()
        exit()

def drawPoints(img, points):
    offset_x, offset_y = 300, 300  # centro visual del mapa

    for point in points:
        cv2.circle(img, (point[0] + offset_x, point[1] + offset_y), 3, (0, 0, 255), cv2.FILLED)
    
    # Punto actual
    cv2.circle(img, (points[-1][0] + offset_x, points[-1][1] + offset_y), 5, (0, 255, 0), cv2.FILLED)
    
    # Texto de posición
    cv2.putText(
        img,
        f'({points[-1][0] / 100:.1f}, {points[-1][1] / 100:.1f})m',
        (points[-1][0] + offset_x + 10, points[-1][1] + offset_y + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (255, 0, 255), 1
    )


def explore_square():
    global x, y, points
    steps = int(100 / fSpeed)
    for dx, dy in [(20, 0), (0, 20), (-20, 0), (0, -20)]:
        for _ in range(steps):
            safe_send_rc(dx, dy, 0, 0)
            sleep(interval)
            x += int(dx * interval)
            y -= int(dy * interval)  # ¡clave!
            points.append((x, y))
    safe_send_rc(0, 0, 0, 0)

def return_home():
    global x, y, points, sector_count
    print("↩️ Regresando a casa...")
    safe_send_rc(0, 0, 0, 100)
    sleep(2)
    safe_send_rc(0, 0, 0, 0)
    total_return = sector_count * 100
    steps = int(total_return / fSpeed)
    for _ in range(steps):
        safe_send_rc(0, 20, 0, 0)
        sleep(interval)
        y += int(dInterval)  # Regresar se dibuja hacia abajo

        points.append((x, y))
    safe_send_rc(0, 0, 0, -100)
    sleep(2)
    safe_send_rc(0, 0, 0, 0)
    me.land()
    x, y = 0, 0
    points.append((x, y))  # ← Esto asegura que el mapa termina en el centro
    sector_count = 0

      # 👉 Limpiar el recorrido y dejar solo el centro
    x, y = 0, 0
    points = [(x, y)]
    sector_count = 0

# =================== CONEXIÓN AL DRON ===================
me = tello.Tello()
print("🔌 Verificando conexión con el dron Tello...")
try:
    me.connect()
    battery = me.get_battery()
    print(f"✅ Conectado al dron. Batería: {battery}%")
except Exception as e:
    print(f"❌ Error al conectar con el dron: {e}")
    exit()

try:
    me.streamoff()
except:
    pass
me.streamon()
frame_reader = me.get_frame_read()

# =================== MODELO YOLO ===================
model = YOLO(
    "runs/detect/yolo_glaciar_model53/weights/best.pt"
)
os.makedirs("exploracion", exist_ok=True)

# =================== DETECCIÓN EN HILO ===================
def detection_loop():
    global frame_reader
    frame_counter = 0
    error_count = 0
    MAX_ERRORS = 5

    while running:
        try:
            frame_counter += 1
            raw_frame = None
            try:
                raw_frame = frame_reader.frame
            except Exception as e:
                print("⚠️ Error al obtener frame del dron:", e)
                error_count += 1

            if raw_frame is None:
                error_count += 1
                print(f"⚠️ Frame no disponible. Intento {error_count}/{MAX_ERRORS}")
                if error_count >= MAX_ERRORS:
                    print("🔄 Reiniciando stream de video del dron...")
                    try:
                        me.streamoff()
                        sleep(1)
                        me.streamon()
                        frame_reader = me.get_frame_read()
                        error_count = 0
                    except Exception as e:
                        print("❌ No se pudo reiniciar el stream:", e)
                        me.land()
                        break
                continue
            else:
                error_count = 0
            frame = raw_frame.copy()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            frame = cv2.flip(frame, 0)

            if frame_counter % 20 == 0:
                input_frame = cv2.resize(frame, (320, 320))
                results = model(input_frame, verbose=False)[0]

                h_orig, w_orig = frame.shape[:2]
                scale_x = w_orig / 320
                scale_y = h_orig / 320

                for box in results.boxes:
                    conf = float(box.conf[0])
                    if conf > 0.8:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        x1 = int(x1 * scale_x)
                        x2 = int(x2 * scale_x)
                        y1 = int(y1 * scale_y)
                        y2 = int(y2 * scale_y)

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                        )

                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        # ✅ CORREGIDO: guardar coordenadas reales sin dividir
                        filename = (
                            f"exploracion/glaciar_{timestamp}_x{x}_y{y}.jpg"
                        )
                        cv2.imwrite(filename, frame)
                        with open("exploracion/detecciones_glaciares.txt", "a") as f:
                            f.write(f"{timestamp}, x={x}, y={y}\n")

            cv2.imshow("Vista del Dron", cv2.resize(frame, (480, 320)))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except Exception as e:
            print("Error en detección:", e)

threading.Thread(target=detection_loop, daemon=True).start()
threading.Thread(target=map_loop, daemon=True).start()

# =================== MENÚ PRINCIPAL ===================
while running:

    if menu_etapa == 1:
        print("=== MENÚ INICIAL ===")
        print("[1] Despegar")
        print("[2] Finalizar")
        op = input("Selecciona una opción: ")

        if op == "1":
            print("🛫 Despegando...")
            me.takeoff()
            sleep(2)
            menu_etapa = 2
            clear_console()
        elif op == "2":
            print("🛑 Finalizando...")
            me.land()
            running = False
            clear_console()
            break

    elif menu_etapa == 2:
        print("=== MENÚ DE VUELO ===")
        print("[1] Explorar primer sector")
        print("[2] Explorar siguiente sector")
        print("[3] Regresar a casa")
        op = input("Selecciona una opción: ")

        if op == "1":
            print("📦 Explorando primer sector...")
            explore_square()
            sector_count = 1
            clear_console()

        elif op == "2":
            print("📦 Explorando siguiente sector...")
            steps = int(200 / fSpeed)

            # Mover enfrente antes de explorar
            for _ in range(steps):
                safe_send_rc(0, 20, 0, 0)  # desplazamiento frontal
                sleep(interval)
                y -= int(dInterval)
                points.append((x, y))

            explore_square()
            sector_count += 1
            clear_console()

        elif op == "3":
            return_home()
            menu_etapa = 1
            clear_console()

# =================== FINALIZACIÓN ===================
cv2.destroyAllWindows()
try:
    me.streamoff()
except:
    pass
