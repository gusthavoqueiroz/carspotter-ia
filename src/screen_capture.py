import mss
import numpy as np
import cv2

with mss.mss() as captura:
    # Obtendo o monitor principal (índice 1)
    monitor = captura.monitors[2]

    while True:

        frame = captura.grab(monitor)

        # Transformando os dados em uma matriz que o OpenCV possa manipular
        frame = np.array(frame)

        # Convertendo o frame de BGRA para BGR (OpenCV usa BGR)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        cv2.imshow("CarSpotter AI - Captura de Tela", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Fecha as janelas criadas pelo OpenCV
    cv2.destroyAllWindows()