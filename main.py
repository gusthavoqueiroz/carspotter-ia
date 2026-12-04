# Importando a biblioteca OpenCV
import cv2

camera = cv2.VideoCapture(0)

while True:
    # Salvando booleano de sucesso e o frame capturado
    sucesso, frame = camera.read()

    frame = cv2.flip(frame, 1)  # Flip horizontal do frame

    if not sucesso:
        print("Erro ao capturar o vídeo.")
        break

    # Exibindo o frame capturado
    cv2.imshow("CarSpotter AI", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Liberando a câmera para outros programas
camera.release()

# Fechas as janelas criadas pelo OpenCV
cv2.destroyAllWindows()