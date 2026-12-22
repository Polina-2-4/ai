# Практический билет № 16 — Проектирование интерфейсов
# ФИО, группа: впишите свои данные

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Сохраняем графики в PNG без отдельного окна.
import matplotlib.pyplot as plt

# CSV должен находиться рядом с этим файлом.
folder = Path(__file__).resolve().parent
file = folder / 'data.csv'

# 1. Подготовка данных (20 баллов)
print('\n1. Подготовка данных')
df = pd.read_csv(file)
print('Первые пять строк:\n', df.head())
print('Типы столбцов:\n', df.dtypes)
print('Пропуски до очистки:\n', df.isna().sum())
print('Число полных повторов:', df.duplicated().sum())

df = df.drop_duplicates()
mean_homework = df['homework'].mean()
df['homework'] = df['homework'].fillna(mean_homework)

print(f'Среднее homework для заполнения: {mean_homework:.2f}')
print('Пропуски после очистки:\n', df.isna().sum())
print('Повторы после очистки:', df.duplicated().sum())
print('Количество строк после очистки:', len(df))

# 2. Анализ данных (10 баллов)
print('\n2. Анализ данных')
threshold = 50
average_attendance = df['attendance'].mean()
max_hours = df['study_hours'].max()
passed_count = (df['passed'] == 1).sum()
failed_count = (df['passed'] == 0).sum()
passed_percent = passed_count / len(df) * 100
low_attendance = df[df['attendance'] < threshold]

print(f'Средняя посещаемость: {average_attendance:.2f}%')
print('Максимум часов подготовки:', max_hours)
print(f'Сдали: {passed_count} ({passed_percent:.2f}%)')
print(f'ID студентов с посещаемостью ниже {threshold}%:', low_attendance['student_id'].tolist())
print('Количество:', len(low_attendance))
print('Вывод: этим студентам стоит предложить консультацию, '
      'поскольку низкая посещаемость может означать пробелы в знаниях.')

# 3. Визуализация (10 баллов)
print('\n3. Визуализация')
plt.figure(figsize=(8, 5))
counts, bins, _ = plt.hist(df['attendance'], bins=10, color='steelblue', edgecolor='black')
plt.title('Распределение посещаемости')
plt.xlabel('Посещаемость, %')
plt.ylabel('Количество студентов')
plt.tight_layout()
plt.savefig(folder / 'attendance.png', dpi=150)
plt.close()

# Находим самый частый интервал гистограммы.
i = counts.argmax()
print(f'Вывод по гистограмме: наиболее частый интервал '
      f'{bins[i]:.1f}–{bins[i+1]:.1f}% — {int(counts[i])} студентов.')

plt.figure(figsize=(6, 5))
plt.bar(['Сдали', 'Не сдали'], [passed_count, failed_count], color=['seagreen', 'indianred'])
plt.title('Результаты экзамена')
plt.xlabel('Результат')
plt.ylabel('Количество студентов')
plt.tight_layout()
plt.savefig(folder / 'passed.png', dpi=150)
plt.close()
print(f'Вывод по диаграмме: сдали {passed_count}, не сдали {failed_count} студентов.')

# 4. Кластеризация и классификация (10 баллов)
print('\n4. Кластеризация и классификация')
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Масштабируем два признака, чтобы они были сопоставимы.
group_data = df[['attendance', 'study_hours']].copy()
scaled = StandardScaler().fit_transform(group_data)
km = KMeans(n_clusters=3, n_init=10, random_state=42)
group_data['cluster'] = km.fit_predict(scaled)
print('Размеры кластеров:\n', group_data['cluster'].value_counts().sort_index())
summary = group_data.groupby('cluster')['attendance'].mean()
print('Средняя посещаемость по кластерам:\n', summary)
print(f'Самая низкая средняя посещаемость: кластер {summary.idxmin()}, {summary.min():.2f}%.')

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Используем исходный CSV: среднее для пропусков вычисляется только на train.
source = pd.read_csv(file).drop_duplicates()
features = ['attendance', 'homework', 'study_hours']
X = source[features]
y = source['passed']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
imputer = SimpleImputer(strategy='mean')
scaler = StandardScaler()
train = scaler.fit_transform(imputer.fit_transform(X_train))
test = scaler.transform(imputer.transform(X_test))

tree3 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree3.fit(train, y_train)
print('Дерево глубины 3 обучено.')

# 5. Прогнозирование (10 баллов)
print('\n5. Прогнозирование')
tree5 = DecisionTreeClassifier(max_depth=5, random_state=42)
tree5.fit(train, y_train)
lr = LogisticRegression(max_iter=1000)
lr.fit(train, y_train)
models = {'tree3': tree3, 'tree5': tree5, 'lr': lr}
scores = {}
for name, model in models.items():
    prediction = model.predict(test)
    scores[name] = accuracy_score(y_test, prediction)
    print(f'{name}: Accuracy = {scores[name]:.4f}')

# Данные нового студента из билета 16.
student = pd.DataFrame([[72, 13, 14]], columns=features)
prepared = scaler.transform(imputer.transform(student))
# Выбираем модель с максимальной Accuracy; при равенстве — первую.
best_name = max(scores, key=scores.get)
best = models[best_name]
result = best.predict(prepared)[0]
print('Лучшая модель:', best_name)
print('Прогноз:', result)
print('Расшифровка:', 'сдаст экзамен' if result == 1 else 'не сдаст экзамен')
print('Ориентир Accuracy >= 0.75:', 'достигнут' if scores[best_name] >= 0.75 else 'не достигнут')
if scores[best_name] < 0.75:
    print('Рекомендация: проверить подготовку лично; качества модели недостаточно.')
elif result == 0:
    print('Рекомендация: предложить дополнительную консультацию.')
else:
    print('Рекомендация: продолжать обычную подготовку; дополнительная консультация по желанию.')
print('Прогноз не является гарантией результата экзамена.')
