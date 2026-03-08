import cv2
import time
from ultralytics import YOLO

# --- НАСТРОЙКИ ---
MODEL_PATH = 'runs/detect/train-yolo26-100ep-07032026/weights/best.pt'  # Путь к твоей лучшей модели
PRINT_INTERVAL = 1.0  # Интервал вывода в консоль (в секундах)
CONFIDENCE_THRESHOLD = 0.5  # Порог уверенности (от 0 до 1)


# -----------------

def run_camera():
    # Загружаем модель
    model = YOLO(MODEL_PATH)

    # Открываем камеру (0 — обычно встроенная или первая USB-камера)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Ошибка: Не удалось открыть камеру")
        return

    last_print_time = time.time()

    print("Нажми 'q' для выхода")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # verbose=False отключает технический спам в консоли
        # stream=True нужен для высокой скорости на 5080
        results = list(model(frame, stream=True, conf=CONFIDENCE_THRESHOLD, verbose=False))

        current_names = []
        annotated_frame = frame.copy()  # Берем чистый кадр для отрисовки

        for r in results:
            # Отрисовываем рамки
            annotated_frame = r.plot()

            for box in r.boxes:
                class_id = int(box.cls[0])
                name = model.names[class_id]
                current_names.append(name)

        # Вывод в консоль только по таймеру
        current_time = time.time()
        if current_time - last_print_time >= PRINT_INTERVAL:
            if current_names:
                # set() убирает дубликаты, если в кадре два раза один и тот же человек
                unique_names = ", ".join(set(current_names))
                print(f"[{time.strftime('%H:%M:%S')}] Вижу: {unique_names}")
            else:
                print(f"[{time.strftime('%H:%M:%S')}] В кадре пусто")

            last_print_time = current_time

        cv2.imshow("YOLO Family Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':

    run_camera()
