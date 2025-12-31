# ЯЧЕЙКА 2: ИЗВЛЕЧЕНИЕ ДАННЫХ (ваш extract_sample.py)
print("ЭТАП 2: Извлечение данных за декабрь 2023 года")

import pandas as pd
from datetime import datetime

# Целевой период: декабрь 2023
start_date = datetime(2023, 12, 1)
end_date = datetime(2023, 12, 31)

print(f" Период: {start_date.date()} по {end_date.date()}")

# Список для хранения отфильтрованных данных
filtered_chunks = []
chunk_counter = 0

print("\n Чтение файла...")

# Чтение по частям (chunks)
for chunk in pd.read_csv('yambda_full.csv.gz',
                         compression='gzip',
                         chunksize=10000):  # 10,000 строк за раз

    chunk_counter += 1
    print(f"  Чанк {chunk_counter}: {len(chunk)} строк")

    # Преобразование timestamp в дату
    chunk['datetime'] = pd.to_datetime(chunk['timestamp'], unit='s')

    # Фильтрация для сохранения только декабря 2023
    mask = (chunk['datetime'] >= start_date) & (chunk['datetime'] <= end_date)
    filtered_chunk = chunk[mask]

    if len(filtered_chunk) > 0:
        filtered_chunks.append(filtered_chunk)
        print(f"    → {len(filtered_chunk)} строк сохранено")

    # Останавливаемся после 5 чанков для скорости
    if chunk_counter >= 5:
        print("    Остановка после 5 чанков (достаточно для теста)")
        break

# Объединение всех отфильтрованных чанков
if filtered_chunks:
    filtered_data = pd.concat(filtered_chunks, ignore_index=True)

    
    print(" ИЗВЛЕЧЕНИЕ УСПЕШНО!")
    

    print(f"\n РЕЗУЛЬТАТЫ:")
    print(f"• Извлеченных строк: {len(filtered_data):,}")
    print(f"• Фактический период: {filtered_data['datetime'].min().date()} по {filtered_data['datetime'].max().date()}")
    print(f"• Уникальных пользователей: {filtered_data['user_id'].nunique()}")
    print(f"• Уникальных треков: {filtered_data['track_id'].nunique()}")

    print(f"\n  ПРЕДПРОСМОТР (первые 5 строк):")
    print(filtered_data.head())

    print(f"\n РАСПРЕДЕЛЕНИЕ:")
    for event, count in filtered_data['event_type'].value_counts().items():
        percentage = (count / len(filtered_data)) * 100
        print(f"  • {event}: {count} ({percentage:.1f}%)")

    # Сохранение для отчета
    filtered_data.to_csv('resultat_extraction.csv', index=False)
    print(f"\n Результат сохранен: 'resultat_extraction.csv'")

else:
    print(" Данные не извлечены.")
