from ultralytics import YOLO

def train():
    # Загружаем тяжелую модель YOLO26x
    model = YOLO('yolo26x.pt')

    # Запускаем обучение
    model.train(
        data='My-First-Project-5-yolo26/data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,      # Если будет ошибка "Out of Memory", уменьши до 8
        device=0,      # Твоя RTX 5080
        workers=8,     # Потоки процессора для подготовки фото
        plots=True     # Чтобы YOLO рисовала графики обучения в папке runs
    )

if __name__ == '__main__':
    train()