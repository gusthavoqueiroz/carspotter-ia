import cv2
from ultralytics import YOLO
import mss
import numpy as np

# Carregando o modelo pré-treinado YOLOv8n
modelo = YOLO("src/yolov8n.pt")  

with mss.mss() as captura:
    monitor = captura.monitors[1]

    frame = captura.grab(monitor)
    frame = np.array(frame)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    # Fazendo a detecção de objetos no frame capturado
    resultados = modelo.predict(frame)

    # Desenhando as detecções no frame
    frame = resultados[0].plot()      

    cv2.imshow("Detecção de Objetos", frame)

    cv2.waitKey(0)

cv2.destroyAllWindows()


