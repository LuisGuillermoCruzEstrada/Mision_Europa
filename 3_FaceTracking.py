import time
import cv2
import numpy as np
from djitellopy import tello

# Crear la instancia del dron y conectarse
me = tello.Tello()
me.connect()

# Mostrar la batería actual del dron
print("[INFO] Batería del dron:", me.get_battery(), "%")

# Encender la transmisión de video del dron
me.streamon()

# Esperar unos segundos para asegurar que la cámara esté lista
time.sleep(2)

# Despegar el dron
me.takeoff()

#me.move_up(70)  # Subir 70 cm
time.sleep(3)   # Esperar 2 segundos para que termine el movimiento

# Detener el movimiento para que no se desplace al iniciar
me.send_rc_control(0, 0, 20, 0)
time.sleep(2)

# Dimensiones del frame que vamos a trabajar (ancho, alto)
w, h = 360, 240

# Rango de distancia (área del rostro) para mantener posición
fbRange = [6200, 6800]

# Parámetros PID: proporcional, derivativo, integral
pid = [0.4, 0.4, 0]
pError = 0

# Función para detectar caras
def findFace(img):
    # Cargar el clasificador Haar para rostros
    faceCascade = cv2.CascadeClassifier("Resources/haarcascade_frontalface_alt.xml")
    
    # Convertir imagen a escala de grises para detección
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detectar caras en la imagen
    faces = faceCascade.detectMultiScale(imgGray, 1.2, 8)

    myFaceListC = []      # Lista de centros de cara detectada
    myFaceListArea = []   # Lista de áreas de cada cara detectada

    # Dibujar cada rostro detectado
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cx = x + w // 2
        cy = y + h // 2
        area = w * h

        cv2.circle(img, (cx, cy), 5, (0, 255, 0), cv2.FILLED)
        myFaceListC.append([cx, cy])
        myFaceListArea.append(area)

    # Si se detectó al menos una cara, devolver la más grande
    if len(myFaceListArea) != 0:
        i = myFaceListArea.index(max(myFaceListArea))
        return img, [myFaceListC[i], myFaceListArea[i]]
    else:
        return img, [[0, 0], 0]

# Función para seguir la cara detectada
def trackFace(info, w, pid, pError):
    area = info[1]
    x, y = info[0]
    fb = 0  # Movimiento hacia adelante/atrás

    error = x - w // 2  # Desfase respecto al centro horizontal
    speed = pid[0] * error + pid[1] * (error - pError)
    speed = int(np.clip(speed, -100, 100))  # Limitar velocidad de rotación

    # Ajuste de movimiento hacia adelante/atrás basado en el tamaño del rostro
    if fbRange[0] < area < fbRange[1]:
        fb = 0
    elif area > fbRange[1]:
        fb = -20  # Alejarse
    elif area < fbRange[0] and area != 0:
        fb = 20   # Acercarse

    # Si no se detecta rostro, detener rotación
    if x == 0:
        speed = 0
        error = 0

    print("[INFO] Velocidad YAW:", speed, "| Avance/Retroceso (fb):", fb)

    # Enviar comandos de movimiento: izquierda/derecha, adelante/atrás, arriba/abajo, rotación
    me.send_rc_control(0, fb, 0, speed)

    return error

# Bucle principal
while True:
    # Leer el frame actual desde la cámara del dron
    img = me.get_frame_read().frame

    # Redimensionar imagen para mejorar rendimiento
    img = cv2.resize(img, (w, h))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Detectar y rastrear rostro
    img, info = findFace(img)
    pError = trackFace(info, w, pid, pError)

    # Mostrar el video con detección
    cv2.imshow("Vista del Dron", img)

    # Presionar 'q' para aterrizar y salir
    if cv2.waitKey(1) & 0xFF == ord('q'):
        me.land()
        break
