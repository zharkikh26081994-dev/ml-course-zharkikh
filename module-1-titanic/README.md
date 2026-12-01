# 🚢 Module 1 — Titanic: EDA + бинарная классификация

**Автор:** Жарких Дмитрий Андреевич, АСОиУбз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Модуль 1:** Введение в Data Science и EDA  
**Дата обучения модели:** 2026-12-01

Полный отчёт — в [`notebook.ipynb`](./notebook.ipynb): 14 разделов, от постановки
задачи и EDA до сохранения модели, загрузки её из репозитория и проверки инференса.

---

## 📊 Результаты

Тестовая выборка: 179 объектов (20% от train), `random_state=42`, `stratify=y`.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | Время обучения |
|--------|----------|-----------|--------|-----|---------|----------------|
| **Logistic Regression** ⭐ | **0.8045** | 0.7833 | **0.6812** | **0.7287** | **0.8486** | 0.004 с |
| Decision Tree | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8132 | 0.001 с |
| Random Forest (бонус) | 0.8045 | **0.7931** | 0.6667 | 0.7244 | 0.8436 | 0.234 с |
| Decision Tree + GridSearchCV (бонус) | 0.8045 | 0.8036 | 0.6522 | 0.7200 | 0.8275 | 3.0 с |

**Лучшая модель:** Logistic Regression, **ROC-AUC = 0.8486** (требование ≥ 0.80 выполнено).

**Ключевые инсайты:**

- **Пол — сильнейший предиктор:** женщины выживали в 74.2% случаев, мужчины — в 18.9%.
- **Класс билета:** 1-й — 63.0%, 2-й — 47.3%, 3-й — 24.2%.
- **Размер семьи:** одиночки 30.4%, семьи 2–4 человека 55–72%, семьи 5+ около 20%.
- **Возраст:** дети (0–12) — 58.0%, пожилые (60+) — 22.7%.

---

## 🚀 Быстрый старт

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Загрузка модели из репозитория (без переобучения)

```python
import joblib
import json
import requests
from io import BytesIO

BASE_URL = ("https://raw.githubusercontent.com/zharkikh26081994-dev/"
            "ml-course-zharkikh/main/module-1-titanic")

# Модель, scaler, LabelEncoder и список признаков
model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
le_sex = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

### Предсказание для нового пассажира

```python
import pandas as pd

def predict_passenger(passenger_data, model, scaler, feature_cols, le_sex):
    """Возвращает (класс, вероятность выживания)."""
    family_size = passenger_data["SibSp"] + passenger_data["Parch"] + 1
    row = {
        "Pclass": passenger_data["Pclass"],
        "Sex_Encoded": int(le_sex.transform([passenger_data["Sex"]])[0]),
        "Age": passenger_data["Age"],
        "SibSp": passenger_data["SibSp"],
        "Parch": passenger_data["Parch"],
        "Fare": passenger_data["Fare"],
        "Family_Size": family_size,
        "Is_Alone": int(family_size == 1),
        "Embarked_Q": int(passenger_data["Embarked"] == "Q"),
        "Embarked_S": int(passenger_data["Embarked"] == "S"),
    }
    X_new = pd.DataFrame([row])[feature_cols].astype(float)
    pred = int(model.predict(scaler.transform(X_new))[0])
    proba = float(model.predict_proba(scaler.transform(X_new))[0, 1])
    return pred, proba

# Женщина, 1-й класс, 25 лет, с мужем, дорогой билет
pred, proba = predict_passenger(
    {"Pclass": 1, "Sex": "female", "Age": 25, "SibSp": 1, "Parch": 0,
     "Fare": 100.0, "Embarked": "C"},
    model, scaler, feature_cols, le_sex,
)
print(f"Выживет: {pred}, вероятность: {proba:.1%}")   # -> 1, 96.1%
```

---

## 📁 Структура

```
module-1-titanic/
├── README.md                        ← этот файл
├── notebook.ipynb                   ← полный отчёт (14 разделов)
├── requirements.txt                 ← зависимости
├── data/
│   ├── train.csv                    ← 891 строка, есть Survived
│   ├── test.csv                     ← 418 строк, без Survived
│   ├── gender_submission.csv        ← пример формата ответа Kaggle
│   ├── submission.csv               ← предсказание для test.csv
│   └── titanic_info.md              ← описание датасета
├── models/
│   ├── lr_model.pkl                 ← Logistic Regression (лучшая модель)
│   ├── dt_model.pkl                 ← Decision Tree
│   ├── rf_model.pkl                 ← Random Forest (бонус)
│   ├── dt_tuned.pkl                 ← Decision Tree после GridSearchCV (бонус)
│   ├── scaler.pkl                   ← StandardScaler для LR
│   ├── le_sex.pkl                   ← LabelEncoder для пола
│   ├── feature_cols.json            ← список признаков в правильном порядке
│   └── metrics.json                 ← метрики всех моделей + дата обучения
└── examples/
    ├── eda_plots.png                ← 6 графиков EDA
    ├── eda_embarked.png             ← выживаемость по порту посадки
    ├── confusion_matrices.png       ← матрицы ошибок LR и DT
    ├── roc_curves.png               ← ROC-кривые всех моделей
    ├── lr_coefficients.png          ← коэффициенты логистической регрессии
    ├── feature_importance.png       ← важность признаков DT и RF
    └── decision_tree.png            ← структура дерева (3 уровня)
```

---

## ⚠️ Важно про кодирование пола

`LabelEncoder` для этого датасета даёт **`female → 0`, `male → 1`**. Ручное
кодирование `1 if Sex == 'female' else 0` (встречается в шаблонах) **инвертирует
признак**: модель будет интерпретировать пол наоборот, и все предсказания станут
неверными. В этом проекте кодирование выполняется **только** через сохранённый
`le_sex.transform()`, и сам encoder лежит в `models/le_sex.pkl`.

---

## 📦 Данные

Источник: [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic).

Подробное описание столбцов, пропусков и распределения классов —
в [`data/titanic_info.md`](./data/titanic_info.md).

---

## 🔧 Воспроизводимость

```bash
jupyter notebook notebook.ipynb
# или запустить целиком без открытия браузера:
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук выполняется из папки `module-1-titanic/`, все пути относительные.
Полный прогон занимает около 30 секунд, из них ~3 с — `GridSearchCV`.
