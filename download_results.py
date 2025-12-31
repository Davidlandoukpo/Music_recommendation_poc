# ЯЧЕЙКА 3: ЗАГРУЗКА ФАЙЛОВ
print("Загрузка файлов для вашего отчета...")

from google.colab import files

# 1. Загрузить результаты извлечения
files.download('resultat_extraction.csv')

# 2. Опционально: загрузить исходные данные
# files.download('yambda_full.csv.gz')

print("\n Файлы готовы!")
print("Они будут в ваших загрузках.")
print("\nТеперь вы можете скопировать результаты в ваш отчет Word.")
