import cv2
import mediapipe as mp
from djitellopy import Tello
import time

# Inicializar el dron
drone = Tello()
drone.connect()
print("Batería:", drone.get_battery())

# Activar cámara del dron
drone.streamon()

# Inicializar MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Control de gestos
gesto_detectado = ""
ultimo_gesto = ""
tiempo_ultimo_gesto = 0
tiempo_espera = 2  # segundos

# Función para detectar dedos
def dedos_levantados(hand_landmarks):
    dedos = []
    tips_ids = [8, 12, 16, 20]  # Índice, medio, anular, meñique
    for tip in tips_ids:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            dedos.append(1)
        else:
            dedos.append(0)
    return dedos

# Bucle principal
while True:
    frame = drone.get_frame_read().frame
    frame = cv2.resize(frame, (640, 480))
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesto_detectado = ""
    ahora = time.time()

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            dedos = dedos_levantados(handLms)

            if dedos == [1, 0, 0, 0]:  # Solo índice
                gesto_detectado = "Subir"
                if ahora - tiempo_ultimo_gesto > tiempo_espera:
                    drone.send_rc_control(0, 0, 30, 0)
                    tiempo_ultimo_gesto = ahora

            elif dedos == [1, 1, 0, 0]:  # Índice y medio
                gesto_detectado = "Bajar"
                if ahora - tiempo_ultimo_gesto > tiempo_espera:
                    drone.send_rc_control(0, 0, -30, 0)
                    tiempo_ultimo_gesto = ahora

            elif dedos == [1, 0, 0, 1]:  # Cuernos
                gesto_detectado = "Flip"
                if ahora - tiempo_ultimo_gesto > tiempo_espera:
                    drone.flip_left()
                    #tiempo_ultimo_gesto = ahora

            mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # Mostrar texto del gesto detectado
    if gesto_detectado:
        cv2.putText(frame, f"Gesto: {gesto_detectado}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Vista del Dron - Control por gestos", frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('t'):
        drone.takeoff()
    elif key == ord('l'):
        drone.land()

# Apagar todo
drone.streamoff()
cv2.destroyAllWindows()
