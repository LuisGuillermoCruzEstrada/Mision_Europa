from deepface import DeepFace
import cv2
import os

# Diccionario con traducción y sticker
traducciones = {
    "angry": ("Enojado", "stickers/angry.png"),
    "disgust": ("Disgusto", "stickers/disgust.png"),
    "fear": ("Miedo", "stickers/fear.png"),
    "happy": ("Feliz", "stickers/happy.png"),
    "sad": ("Triste", "stickers/sad.png"),
    "surprise": ("Sorpresa", "stickers/surprise.png"),
    "neutral": ("Neutral", "stickers/neutral.png")
}

# Función para cargar los stickers PNG con canal alfa
def load_stickers():
    stickers = {}
    for key, (_, path) in traducciones.items():
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            stickers[key] = img
    return stickers

# Función para superponer imagen con transparencia
def overlay_sticker(bg, sticker, x, y):
    if sticker is None:
        return bg
    h, w = sticker.shape[:2]
    if y + h > bg.shape[0] or x + w > bg.shape[1]:
        return bg
    alpha_s = sticker[:, :, 3] / 255.0
    alpha_b = 1.0 - alpha_s
    for c in range(3):
        bg[y:y+h, x:x+w, c] = (alpha_s * sticker[:, :, c] +
                               alpha_b * bg[y:y+h, x:x+w, c])
    return bg

# Iniciar cámara y cargar stickers
cap = cv2.VideoCapture(0)
stickers = load_stickers()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        emotion = result[0]['dominant_emotion']
        print("Emoción detectada:", emotion)

        # Obtener traducción y sticker
        texto, _ = traducciones.get(emotion, ("Desconocido", None))
        sticker = stickers.get(emotion, None)

        # Mostrar texto traducido
        cv2.putText(frame, f"Emocion: {texto}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Agregar sticker debajo del texto
        frame = overlay_sticker(frame, sticker, 30, 60)

    except Exception as e:
        print("Error:", e)

    cv2.imshow("Detector de Emociones", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
