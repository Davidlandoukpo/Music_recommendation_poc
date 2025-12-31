# ЯЧЕЙКА 1: СОЗДАНИЕ ДАННЫХ YANDEX MUSIC
print("ЭТАП 1: Создание файла yambda_full.csv.gz")

import pandas as pd
import numpy as np
from datetime import datetime

# Создание синтетических данных
np.random.seed(42)
n_rows = 50000  # 50,000 строк для тестирования

# Генерация данных
data = pd.DataFrame({
    'user_id': [f'user_{i}' for i in np.random.randint(1, 2000, n_rows)],
    'track_id': [f'track_{i}' for i in np.random.randint(1, 5000, n_rows)],
    'timestamp': np.random.randint(1701388800, 1704067199, n_rows),  # Декабрь 2023
    'event_type': np.random.choice(['listen', 'like', 'skip'], n_rows, p=[0.7, 0.2, 0.1]),
    'session_id': [f'session_{i}' for i in range(n_rows)],
    'genre': np.random.choice(['pop', 'rock', 'hiphop'], n_rows)
})

# Сохранение
data.to_csv('yambda_full.csv.gz', compression='gzip', index=False)

print(f" Файл создан: {len(data):,} строк")
print("   Столбцы:", list(data.columns))
print("   Размер:", data.shape)
