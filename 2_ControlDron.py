from djitellopy import tello
from time import sleep
import cv2
import KeyPressModule as kp

# Inicializar teclado
kp.init()

# Inicializar dron
me = tello.Tello()
me.connect()
print(f"🔋 Batería: {me.get_battery()}%")

# Iniciar stream de video
me.streamon()

def getKeyInput():
    lr, fb, ud, yv = 0, 0, 0, 0
    speed = 50

    # Roll
    if kp.getKey("LEFT"): lr = -speed
    elif kp.getKey("RIGHT"): lr = speed

    # Pitch
    if kp.getKey("UP"): fb = speed
    elif kp.getKey("DOWN"): fb = -speed

    # Throttle
    if kp.getKey("w"): ud = speed
    elif kp.getKey("s"): ud = -speed

    # Yaw
    if kp.getKey("a"): yv = -speed
    elif kp.getKey("d"): yv = speed

    # Land
    if kp.getKey("l"): me.land()

    # Takeoff
    if kp.getKey("t"): me.takeoff()

    return [lr, fb, ud, yv]

while True:
    # Obtener entrada de teclado
    vals = getKeyInput()
    me.send_rc_control(vals[0], vals[1], vals[2], vals[3])

    # Obtener frame de la cámara
    frame = me.get_frame_read().frame
    frame = cv2.resize(frame, (640, 480))  # Redimensionar si quieres
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) # <--------AGREGAR
    cv2.imshow("🛰️ Cámara del Dron", frame)

    # Salir si se presiona ESC
    if cv2.waitKey(1) & 0xFF == 27:
        me.land()
        break

    sleep(0.05)

cv2.destroyAllWindows()
