# 🎓 ML Course — Портфолио проектов

**Студент:** Жарких Дмитрий Андреевич  
**Группа:** АСОиУбз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2025/2026

Единый репозиторий курса: каждый модуль — в отдельной папке, внутри — полный
отчёт (`notebook.ipynb`), данные, обученные модели и графики.

---

## 📚 Модули курса

| # | Модуль | Тема | Статус | Ссылка |
|---|--------|------|--------|--------|
| 1 | `module-1-titanic` | Введение в Data Science и EDA + бинарная классификация | ✅ Готово | [Открыть](./module-1-titanic/) |
| 2 | `module-2-house-prices` | Предобработка данных и регрессия (House Prices) | ✅ Готово | [Открыть](./module-2-house-prices/) |
| 3 | `module-3-churn` | Ансамблевые методы (Customer Churn) | ⏳ Ожидается | — |

---

## 📊 Сводная таблица результатов

| Модуль | Задача | Лучшая модель | Основная метрика | Дата сдачи |
|--------|--------|---------------|------------------|------------|
| 1 | Бинарная классификация (Titanic) | Logistic Regression | ROC-AUC = **0.849** | 2026-12-01 |
| 2 | Регрессия (House Prices) | LassoCV | R² = **0.921** | 2026-12-05 |
| 3 | Ансамбли (Customer Churn) | — | — | — |

---

## 🗂️ Структура репозитория

```
ml-course-zharkikh/
├── README.md                          ← этот файл
├── .gitignore
├── module-1-titanic/
│   ├── README.md                      ← описание модуля, метрики, быстрый старт
│   ├── notebook.ipynb                 ← полный отчёт (14 разделов)
│   ├── requirements.txt
│   ├── data/                          ← train.csv, test.csv, titanic_info.md
│   ├── models/                        ← .pkl модели, feature_cols.json, metrics.json
│   └── examples/                      ← графики EDA, ROC, матрицы ошибок
└── module-2-house-prices/
    ├── README.md
    ├── notebook.ipynb                 ← полный отчёт (14 разделов)
    ├── requirements.txt
    ├── data/                          ← train.csv, test.csv, house_prices_info.md
    ├── models/                        ← 9 моделей, scaler, feature_cols.json, metrics.json
    └── examples/                      ← графики EDA, остатки, коэффициенты
```

---

## 🚀 Как запустить любой модуль

```bash
git clone https://github.com/zharkikh26081994-dev/ml-course-zharkikh.git
cd ml-course-zharkikh/module-1-titanic      # или module-2-house-prices
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Модели также доступны по raw-ссылке из репозитория — их можно загрузить
через `joblib.load()` без переобучения (пример в README каждого модуля).
