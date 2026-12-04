import cv2
from ultralytics import YOLO
import mss
import numpy as np

# Carregando o modelo pré-treinado YOLOv8n
modelo = YOLO("src/yolov8n.pt")  

# Classes de interesse: carro, moto, ônibus, caminhão
CLASSES = [0, 2, 3, 5, 7]  

with mss.mss() as captura:
    monitor = captura.monitors[1]

    frame = captura.grab(monitor)
    frame = np.array(frame)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    # Selecionando a região com o mouse
    X, Y, largura, altura = cv2.selectROI("Selecione a região", frame)

    # Fecha a janela de seleção
    cv2.destroyAllWindows()

    if largura == 0 or altura == 0:
        print("Nenhuma região selecionada.")
        exit()

    # Definindo a região de captura
    regiao = {
        "left": monitor["left"] + X,
        "top": monitor["top"] + Y,
        "width": largura,
        "height": altura
    }

    # Criando uma janela para exibir a captura
    cv2.namedWindow("CarSpotter AI - Captura de Tela")


    # Se houver mais de dois monitores, mova a janela para o terceiro monitor
    if len(captura.monitors) > 2:
        cv2.moveWindow("CarSpotter AI - Captura de Tela", 
                captura.monitors[2]["left"] + 50,
                captura.monitors[2]["top"] + 50)
    

    while True:
        frame = captura.grab(regiao)
        frame = np.array(frame)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        # Fazendo a detecção de objetos no frame capturado
        resultados = modelo.track(
            frame,
            persist=True,
            classes=CLASSES, 
            conf=0.25,  
            imgsz=960,
            tracker="bytetrack.yaml",
            verbose=False
        )

        # Desenhando as detecções no frame
        frame = resultados[0].plot()  

        cv2.imshow("CarSpotter AI - Captura de Tela", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break

cv2.destroyAllWindows()


