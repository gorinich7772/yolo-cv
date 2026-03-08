import torch
import ultralytics

# 1. Проверяем, видит ли PyTorch видеокарту
print(f"CUDA доступна: {torch.cuda.is_available()}")

# 2. Выводим название видеокарты
if torch.cuda.is_available():
    print(f"Устройство: {torch.cuda.get_device_name(0)}")
    print(f"Свободно памяти: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# 3. Проверка готовности YOLO
ultralytics.checks()