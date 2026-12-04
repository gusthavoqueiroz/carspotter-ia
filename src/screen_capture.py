import mss
import numpy as np
import cv2

with mss.mss() as captura:

    # Selecionando o monitor principal (índice 1) para captura
    monitor = captura.monitors[1]

    frame = captura.grab(monitor)

    # Transformando os dados em uma matriz que o OpenCV possa manipular
    frame = np.array(frame)

    # Convertendo o frame de BGRA para BGR (OpenCV usa BGR)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    # Selecionando a região com o mouse
    x, y, largura, altura = cv2.selectROI( "Selecione a regiao", frame)

    # Fecha as janelas criadas pelo OpenCV
    cv2.destroyAllWindows()

    # Verificando se uma região foi selecionada
    if largura == 0 or altura == 0:
        print("Nenhuma regiao selecionada.")
        exit()

    # Definindo a região de captura
    regiao = {
        "left": monitor["left"] + x,
        "top": monitor["top"] + y,
        "width": largura,
        "height": altura
    }

    cv2.namedWindow("CarSpotter AI - Captura de Tela")

    if len(captura.monitors) > 2:
        cv2.moveWindow("CarSpotter AI - Captura de Tela", 
                captura.monitors[2]["left"] + 50,
                captura.monitors[2]["top"] + 50)

    while True:
        frame = captura.grab(regiao)

        # Transformando os dados em uma matriz que o OpenCV possa manipular
        frame = np.array(frame)

        # Convertendo o frame de BGRA para BGR (OpenCV usa BGR)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        cv2.imshow("CarSpotter AI - Captura de Tela", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# Fecha as janelas criadas pelo OpenCV
cv2.destroyAllWindows()