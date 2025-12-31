# РЕАЛИЗАЦИЯ МОДЕЛИ POPULARITY-BASED
# (Адаптировано для resultat_extraction.csv)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

# 0. СОЗДАНИЕ ПАПОК ПРИ НЕОБХОДИМОСТИ
print("0. Проверка структуры папок...")
os.makedirs('data', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('results', exist_ok=True)
print("   → Структура папок проверена.\n")


# 1. ЗАГРУЗКА ДАННЫХ ИЗ CSV ФАЙЛА

print("1. Загрузка данных из CSV файла...")

# Укажите правильный путь к вашему файлу
csv_file_path = 'resultat_extraction.csv'  # Или полный путь если файл в другой директории

try:
    # Загрузка данных из CSV
    train_df = pd.read_csv(csv_file_path, encoding='utf-8')
    print(f"   Данные загружены из '{csv_file_path}'")
    
    # Проверка структуры данных
    print(f"   Загружено строк: {len(train_df)}")
    print(f"   Столбцы: {list(train_df.columns)}")
    
    # Проверка необходимых столбцов
    # Создание столбцов по умолчанию если они не существуют
    if 'user_id' not in train_df.columns:
        if 'user' in train_df.columns:
            train_df = train_df.rename(columns={'user': 'user_id'})
        elif 'User' in train_df.columns:
            train_df = train_df.rename(columns={'User': 'user_id'})
        else:
            print("   Предупреждение: Столбец 'user_id' не найден, создание столбца по умолчанию...")
            train_df['user_id'] = ['user_' + str(i) for i in range(len(train_df))]
    
    if 'track_id' not in train_df.columns:
        if 'track' in train_df.columns:
            train_df = train_df.rename(columns={'track': 'track_id'})
        elif 'Track' in train_df.columns:
            train_df = train_df.rename(columns={'Track': 'track_id'})
        elif 'song_id' in train_df.columns:
            train_df = train_df.rename(columns={'song_id': 'track_id'})
        else:
            print("   Предупреждение: Столбец 'track_id' не найден, создание столбца по умолчанию...")
            train_df['track_id'] = ['track_' + str(i) for i in range(len(train_df))]
    
    if 'event_type' not in train_df.columns:
        print("    Предупреждение: Столбец 'event_type' не найден, создание столбца по умолчанию...")
        train_df['event_type'] = 'listen'
    
    print("   → Все необходимые столбцы присутствуют.")
    
except FileNotFoundError:
    print(f"    ОШИБКА: Файл '{csv_file_path}' не найден!")
    print("   → Убедитесь, что файл находится в той же директории, что и скрипт.")
    print("   → Или укажите полный путь к файлу.")
    
    # Создание примерных данных для теста
    print("   → Создание примерных данных для теста...")
    np.random.seed(42)
    n_samples = 1000
    train_df = pd.DataFrame({
        'user_id': ['user_' + str(np.random.randint(1, 101)) for _ in range(n_samples)],
        'track_id': ['track_' + str(np.random.randint(1, 51)) for _ in range(n_samples)],
        'event_type': np.random.choice(['listen', 'like', 'skip'], n_samples, p=[0.7, 0.2, 0.1]),
        'genre': np.random.choice(['Pop', 'Rock', 'Jazz', 'Hip-Hop', 'Classical'], n_samples)
    })
    print("   → Примерные данные созданы.")
    
except Exception as e:
    print(f"  ОШИБКА при загрузке файла: {e}")
    exit(1)


# 2. ПРЕДВАРИТЕЛЬНАЯ ОБРАБОТКА ДАННЫХ

print("\n2. Предварительная обработка данных...")

# Создание копии данных для обработки
df = train_df.copy()

# Проверка и преобразование типов данных
print(f"   → Исходные данные: {df.shape[0]} строк, {df.shape[1]} столбцов")

# Удаление дубликатов (если есть)
initial_count = len(df)
df = df.drop_duplicates()
print(f"   → Удалено дубликатов: {initial_count - len(df)}")

# Проверка наличия пропущенных значений
missing_values = df.isnull().sum()
if missing_values.sum() > 0:
    print(f"   → Пропущенные значения:")
    for col, count in missing_values[missing_values > 0].items():
        print(f"        {col}: {count} ({count/len(df)*100:.1f}%)")
    # Удаление строк с пропусками в ключевых столбцах
    key_columns = ['user_id', 'track_id']
    df = df.dropna(subset=key_columns)
    print(f"   → Удалено строк с пропусками в ключевых столбцах: {initial_count - len(df)}")

# 3. АНАЛИЗ И ФИЛЬТРАЦИЯ ДАННЫХ

print("\n3. Анализ и фильтрация данных...")

# Анализ типов событий
event_counts = df['event_type'].value_counts()
print(f"   → Распределение типов событий:")
for event_type, count in event_counts.items():
    percentage = count / len(df) * 100
    print(f"        {event_type}: {count} ({percentage:.1f}%)")

# Фильтрация: оставляем только прослушивания (listen) и лайки (like)
valid_events = ['listen', 'like']
df_filtered = df[df['event_type'].isin(valid_events)].copy()
print(f"   → После фильтрации событий: {len(df_filtered)} строк")

# Анализ жанров
if 'genre' in df_filtered.columns:
    genre_counts = df_filtered['genre'].value_counts()
    print(f"   → Распределение по жанрам:")
    for genre, count in genre_counts.head(10).items():  # Только топ-10
        percentage = count / len(df_filtered) * 100
        print(f"        {genre}: {count} ({percentage:.1f}%)")

# Статистика пользователей и треков
print(f"   → Уникальных пользователей: {df_filtered['user_id'].nunique()}")
print(f"   → Уникальных треков: {df_filtered['track_id'].nunique()}")

# Среднее количество взаимодействий на пользователя
interactions_per_user = df_filtered.groupby('user_id').size()
print(f"   → Среднее взаимодействий на пользователя: {interactions_per_user.mean():.1f}")
print(f"   → Медиана взаимодействий на пользователя: {interactions_per_user.median():.1f}")


# 4. РАСЧЕТ ПОКАЗАТЕЛЯ ПОПУЛЯРНОСТИ ТРЕКО
print("\n4. Расчет метрик популярности для каждого трека...")

# Создание весов для разных типов событий
event_weights = {
    'listen': 1.0,   # Прослушивание - базовый вес
    'like': 2.0,     # Лайк - более значимое действие
    'skip': 0.0      # Пропуск - не учитываем в популярности
}

# Создание столбца веса события
df_filtered['event_weight'] = df_filtered['event_type'].map(event_weights)

# Группировка по трекам и расчет метрик
popularity_metrics = df_filtered.groupby('track_id').agg({
    'user_id': 'nunique',           # Количество уникальных пользователей
    'event_weight': 'sum',          # Суммарный вес взаимодействий
}).reset_index()

# Переименование столбцов для ясности
popularity_metrics.columns = ['track_id', 'unique_users', 'total_weighted_interactions']

# Расчет композитного показателя популярности
# Учитываем и количество уникальных пользователей, и интенсивность взаимодействий
popularity_metrics['popularity_score'] = (
    popularity_metrics['unique_users'] * 0.6 +
    popularity_metrics['total_weighted_interactions'] * 0.4
)

# Нормализация популярности до шкалы 0-100
max_score = popularity_metrics['popularity_score'].max()
if max_score > 0:
    popularity_metrics['normalized_popularity'] = (
        popularity_metrics['popularity_score'] / max_score * 100
    )
else:
    popularity_metrics['normalized_popularity'] = 0

print(f"   → Метрики рассчитаны для {len(popularity_metrics)} треков.")
print(f"   → Максимальный показатель популярности: {popularity_metrics['popularity_score'].max():.2f}")
print(f"   → Минимальный показатель популярности: {popularity_metrics['popularity_score'].min():.2f}")


# 5. ГЛОБАЛЬНЫЙ РЕЙТИНГ (ХИТ-ПАРАД)

print("\n5. Генерация глобального рейтинга (Top-N)...")
TOP_N_GLOBAL = 50
global_ranking = popularity_metrics.sort_values(by='popularity_score', ascending=False).head(TOP_N_GLOBAL)
global_ranking = global_ranking.reset_index(drop=True)

# Добавление информации о жанре если есть
if 'genre' in df_filtered.columns:
    # Берем самый частый жанр для каждого трека
    track_genres = df_filtered.groupby('track_id')['genre'].agg(
        lambda x: x.mode().iloc[0] if not x.mode().empty else 'Unknown'
    )
    track_genres_df = track_genres.reset_index()
    track_genres_df.columns = ['track_id', 'genre']
    global_ranking = global_ranking.merge(track_genres_df, on='track_id', how='left')

# Вывод Top 10
print("\n    ТОП-10 самых популярных треков ")
for i, row in global_ranking.head(10).iterrows():
    genre_info = f" | Жанр: {row['genre']}" if 'genre' in row else ""
    print(f"      {i+1:2d}. ID трека: {str(row['track_id'])[:10]:10} | "
          f"Показатель: {row['popularity_score']:.1f} | "
          f"Пользователи: {row['unique_users']} | "
          f"Взаимодействия: {row['total_weighted_interactions']:.0f}{genre_info}")


# 6. ФУНКЦИЯ РЕКОМЕНДАЦИЙ

def recommend_popular(top_ranking_df, n_recommendations=10, exclude_tracks=None):
    """
    Возвращает N самых популярных рекомендаций.
    
    Parameters:
    - top_ranking_df: DataFrame с рейтингом треков
    - n_recommendations: количество рекомендаций
    - exclude_tracks: список track_id для исключения (уже прослушанных)
    """
    if exclude_tracks is None:
        exclude_tracks = []
    
    # Фильтрация треков, исключая уже прослушанные
    available_tracks = top_ranking_df[~top_ranking_df['track_id'].isin(exclude_tracks)]
    
    # Берем топ-N из доступных треков
    recommendations = list(available_tracks['track_id'].head(n_recommendations))
    
    # Если не хватает рекомендаций, добавляем из полного списка
    if len(recommendations) < n_recommendations:
        extra_needed = n_recommendations - len(recommendations)
        all_tracks = top_ranking_df[~top_ranking_df['track_id'].isin(recommendations + exclude_tracks)]
        extra_recommendations = list(all_tracks['track_id'].head(extra_needed))
        recommendations.extend(extra_recommendations)
    
    return recommendations


# 7. ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ И ВАЛИДАЦИЯ

print("\n6. Примеры использования модели...")

# Пример 1: Для нового пользователя (Cold Start)
print(f"\n   → Для НОВОГО ПОЛЬЗОВАТЕЛЯ (Cold Start):")
N_RECOMMEND = 10
final_recommendations = recommend_popular(global_ranking, n_recommendations=N_RECOMMEND)

for i, track_id in enumerate(final_recommendations, 1):
    track_info = global_ranking[global_ranking['track_id'] == track_id].iloc[0]
    genre_info = f" | Жанр: {track_info['genre']}" if 'genre' in track_info else ""
    print(f"      Рекомендация {i:2d}: Трек {track_id} "
          f"(популярность: {track_info['popularity_score']:.1f}{genre_info})")

# Пример 2: Для существующего пользователя
print(f"\n   → Для СУЩЕСТВУЮЩЕГО ПОЛЬЗОВАТЕЛЯ (пример):")
example_user_id = df_filtered['user_id'].iloc[0]  # Первый пользователь в данных

# Находим треки, которые пользователь уже слушал/лайкал
user_history = df_filtered[df_filtered['user_id'] == example_user_id]['track_id'].unique()
print(f"      Пользователь {example_user_id} уже взаимодействовал с {len(user_history)} треками")

# Получаем персонализированные рекомендации (исключая уже известные)
personalized_recs = recommend_popular(global_ranking, n_recommendations=N_RECOMMEND, 
                                     exclude_tracks=user_history.tolist())

for i, track_id in enumerate(personalized_recs, 1):
    track_info = global_ranking[global_ranking['track_id'] == track_id].iloc[0]
    genre_info = f" | Жанр: {track_info['genre']}" if 'genre' in track_info else ""
    print(f"      Рекомендация {i:2d}: Трек {track_id} "
          f"(популярность: {track_info['popularity_score']:.1f}{genre_info})")


# 8. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ

print("\n7. Сохранение результатов...")

# Сохранение топ-рекомендаций
recommendations_df = pd.DataFrame({'track_id': final_recommendations})
recommendations_df.to_csv('results/top_recommendations.csv', index=False)
print(f"   → Рекомендации сохранены в 'results/top_recommendations.csv'")

# Сохранение полного рейтинга
global_ranking.to_csv('results/full_popularity_ranking.csv', index=False)
print(f"   → Полный рейтинг сохранен в 'results/full_popularity_ranking.csv'")

# Сохранение обработанных данных
df_filtered.to_csv('data/processed/cleaned_data.csv', index=False)
print(f"   → Очищенные данные сохранены в 'data/processed/cleaned_data.csv'")


# 9. ВИЗУАЛИЗАЦИЯ

print("\n8. Генерация визуализации...")
try:
    # Взять Top 20 для графика
    top_20_viz = global_ranking.head(20).copy()
    
    # Создание коротких меток для ID
    top_20_viz['track_label'] = top_20_viz['track_id'].apply(lambda x: f"Трек {str(x)[:8]}...")
    
    # Создание нескольких графиков
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # График 1: Топ-20 по популярности
    ax1 = axes[0, 0]
    bars = ax1.barh(top_20_viz['track_label'], top_20_viz['popularity_score'], color='steelblue', alpha=0.8)
    ax1.invert_yaxis()
    
    # Добавление значений на столбцы
    for i, (bar, score) in enumerate(zip(bars, top_20_viz['popularity_score'])):
        width = bar.get_width()
        ax1.text(width + 0.1, bar.get_y() + bar.get_height()/2, 
                f'{score:.1f}', ha='left', va='center', fontsize=9)
    
    ax1.set_xlabel('Показатель популярности', fontsize=10)
    ax1.set_ylabel('Трек', fontsize=10)
    ax1.set_title('Топ-20 самых популярных треков', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', linestyle='--', alpha=0.3)
    
    # График 2: Распределение по жанрам (если есть данные)
    if 'genre' in global_ranking.columns:
        ax2 = axes[0, 1]
        genre_dist = global_ranking.head(50)['genre'].value_counts()
        
        # Использовать только жанры с хотя бы одним треком
        if len(genre_dist) > 0:
            colors = plt.cm.Set3(np.linspace(0, 1, len(genre_dist)))
            genre_dist.plot(kind='pie', ax=ax2, autopct='%1.1f%%', colors=colors, startangle=90)
            ax2.set_ylabel('')
            ax2.set_title('Распределение жанров в Топ-50', fontsize=12, fontweight='bold')
    
    # График 3: Корреляция между пользователями и взаимодействиями
    ax3 = axes[1, 0]
    ax3.scatter(global_ranking['unique_users'], global_ranking['total_weighted_interactions'], 
               alpha=0.6, color='darkgreen', edgecolors='black', linewidth=0.5)
    
    # Добавление линии тренда
    if len(global_ranking) > 1:
        z = np.polyfit(global_ranking['unique_users'], global_ranking['total_weighted_interactions'], 1)
        p = np.poly1d(z)
        ax3.plot(global_ranking['unique_users'], p(global_ranking['unique_users']), 
                "r--", alpha=0.8, linewidth=2)
    
    ax3.set_xlabel('Количество уникальных пользователей', fontsize=10)
    ax3.set_ylabel('Взвешенные взаимодействия', fontsize=10)
    ax3.set_title('Корреляция: пользователи vs взаимодействия', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # График 4: Распределение показателя популярности
    ax4 = axes[1, 1]
    n_bins = 20
    ax4.hist(global_ranking['popularity_score'], bins=n_bins, color='coral', 
            edgecolor='black', alpha=0.7)
    
    if len(global_ranking) > 0:
        ax4.axvline(global_ranking['popularity_score'].mean(), color='red', 
                   linestyle='dashed', linewidth=2, label=f'Среднее: {global_ranking["popularity_score"].mean():.1f}')
        ax4.axvline(global_ranking['popularity_score'].median(), color='blue', 
                   linestyle='dashed', linewidth=2, label=f'Медиана: {global_ranking["popularity_score"].median():.1f}')
    
    ax4.set_xlabel('Показатель популярности', fontsize=10)
    ax4.set_ylabel('Количество треков', fontsize=10)
    ax4.set_title('Распределение популярности в Топ-50', fontsize=12, fontweight='bold')
    if len(global_ranking) > 0:
        ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('АНАЛИЗ ПОПУЛЯРНОСТИ ТРЕКОВ\nМодель рекомендаций Popularity-Based', 
                fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Сохранение в высоком качестве
    plt.savefig('results/popularity_analysis.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/popularity_analysis.pdf', bbox_inches='tight')
    
    print("   → Графики сохранены как:")
    print("        'results/popularity_analysis.png' (изображение)")
    print("        'results/popularity_analysis.pdf' (векторный)")
    
    # Показать графики
    plt.show()
    
except Exception as e:
    print(f"   → Ошибка при визуализации: {e}")
    print("   → Установите необходимые библиотеки:")
    print("        pip install matplotlib pandas numpy")


# 10. СОХРАНЕНИЕ ПОДРОБНОГО ОТЧЕТА

print("\n9. Создание подробного отчета...")
try:
    # Сохранить сводный отчет
    with open('results/model_report.txt', 'w', encoding='utf-8') as f:
        f.write("ОТЧЕТ ПО МОДЕЛИ POPULARITY-BASED\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Дата выполнения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Исходный файл данных: {csv_file_path}\n")
        f.write(f"Всего строк в исходных данных: {len(train_df)}\n")
        f.write(f"Строк после очистки: {len(df_filtered)}\n")
        f.write(f"Уникальных пользователей: {df_filtered['user_id'].nunique()}\n")
        f.write(f"Уникальных треков: {df_filtered['track_id'].nunique()}\n")
        f.write(f"Проанализировано треков: {len(popularity_metrics)}\n")
        f.write(f"Топ-N в рейтинге: {TOP_N_GLOBAL}\n")
        f.write(f"Рекомендаций на пользователя: {N_RECOMMEND}\n\n")
        
        f.write("СТАТИСТИКА ПО ТИПАМ СОБЫТИЙ:\n")
        f.write("-" * 40 + "\n")
        event_stats = df['event_type'].value_counts()
        for event_type, count in event_stats.items():
            percentage = count / len(df) * 100
            weight = event_weights.get(event_type, 0)
            f.write(f"{event_type:10}: {count:6} ({percentage:5.1f}%) | Вес: {weight}\n")
        
        f.write("\nТОП-20 РЕКОМЕНДАЦИЙ:\n")
        f.write("-" * 60 + "\n")
        for i, row in global_ranking.head(20).iterrows():
            genre_info = f" | Жанр: {row['genre']}" if 'genre' in row else ""
            f.write(f"{i+1:2d}. Трек {row['track_id']} | ")
            f.write(f"Популярность: {row['popularity_score']:6.2f} | ")
            f.write(f"Пользователи: {row['unique_users']:3} | ")
            f.write(f"Взаимодействия: {row['total_weighted_interactions']:6.1f}{genre_info}\n")
        
        f.write("\nМЕТОДОЛОГИЯ:\n")
        f.write("-" * 40 + "\n")
        f.write("Показатель популярности рассчитывается как:\n")
        f.write("Популярность = (Уникальные_пользователи × 0.6) + (Взвешенные_взаимодействия × 0.4)\n")
        f.write("где:\n")
        f.write("  - Уникальные_пользователи: количество разных пользователей, взаимодействовавших с треком\n")
        f.write("  - Взвешенные_взаимодействия: сумма весов взаимодействий (лайк=2, прослушивание=1)\n")
        f.write("  - Пропуски (skip) не учитываются (вес=0)\n")
    
    print("   → Подробный отчет сохранен в 'results/model_report.txt'")
    
except Exception as e:
    print(f"   → Ошибка при создании отчета: {e}")


print(" РЕАЛИЗАЦИЯ МОДЕЛИ POPULARITY-BASED УСПЕШНО ЗАВЕРШЕНА!")
print("\n ИТОГОВАЯ СТАТИСТИКА:")
print(f"   • Загружено строк данных: {len(train_df)}")
print(f"   • Очищено и обработано строк: {len(df_filtered)}")
print(f"   • Уникальных пользователей: {df_filtered['user_id'].nunique()}")
print(f"   • Уникальных треков: {df_filtered['track_id'].nunique()}")
print(f"   • Проанализировано треков для рекомендаций: {len(popularity_metrics)}")
print(f"   • Сгенерировано топ-рекомендаций: {N_RECOMMEND}")
print(f"   • Созданные файлы: См. папку 'results/'")
print("\n Следующий шаг: Добавить этот код в ваш репозиторий GitHub!")
print("="*70)
