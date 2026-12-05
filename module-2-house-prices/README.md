# 🏠 Module 2 — House Prices: предобработка данных и регрессия

**Автор:** Жарких Дмитрий Андреевич, АСОиУбз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Модуль 2:** Предобработка данных и регрессия  
**Дата обучения модели:** 2026-12-05

Полный отчёт — в [`notebook.ipynb`](./notebook.ipynb): 14 разделов, от постановки
задачи регрессии и EDA до сравнения четырёх регуляризованных моделей,
интерпретации коэффициентов и проверки загрузки модели из репозитория.

---

## 📊 Результаты

Тестовая выборка: 292 дома (20% от 1458 после удаления 2 выбросов),
`random_state=42`, целевая в пространстве `log1p`.

| Модель | RMSE (log) | MAE (log) | **R²** | RMSE ($) | MAE ($) |
|--------|-----------|-----------|--------|----------|---------|
| **LassoCV** ⭐ | **0.1157** | **0.0816** | **0.9206** | **$19 534** | **$13 924** |
| ElasticNet | 0.1213 | 0.0849 | 0.9127 | $20 971 | $14 575 |
| Lasso | 0.1213 | 0.0850 | 0.9127 | $20 970 | $14 581 |
| RidgeCV | 0.1246 | 0.0876 | 0.9079 | $21 554 | $15 210 |
| Ridge | 0.1290 | 0.0912 | 0.9013 | $21 953 | $15 566 |
| Linear Regression | 0.1308 | 0.0919 | 0.8984 | $22 137 | $15 663 |
| Gradient Boosting (бонус) | 0.1316 | 0.0900 | 0.8973 | $21 593 | $15 406 |
| Random Forest (бонус) | 0.1436 | 0.0957 | 0.8778 | $24 821 | $16 541 |

**Лучшая модель:** LassoCV, **R² = 0.9206** (требование ≥ 0.88 выполнено),
RMSE ≈ $19 534 (около 10.8% от средней цены $180 921).

**Ключевые инсайты:**

- **Качество отделки — сильнейший предиктор** (`OverallQual`, r = 0.79).
  Медиана цены: качество ≤4 → $105 000, качество ≥9 → $370 878 (**3.5×**).
- **Площадь — второй фактор** (r = 0.709). Медианы по квартилям:
  $123 000 → $155 000 → $184 000 → $239 500.
- **Район даёт разброс в 3.6×**: `NridgHt` $315 000 против `MeadowV` $88 000.
- **Возраст дома:** новый $243 289, старше 60 лет $120 750 (**2×** разница).
- **Lasso отобрал 90 признаков из 238** (обнулил 62.2%), и качество выросло.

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
            "ml-course-zharkikh/main/module-2-house-prices")

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

### Предсказание цены дома

```python
import numpy as np
import pandas as pd

def predict_price(house_data, model, scaler, feature_cols):
    """Возвращает предсказанную цену дома в долларах."""
    d = dict(house_data)

    # Feature Engineering — те же формулы, что при обучении
    d["TotalSF"] = d["TotalBsmtSF"] + d["1stFlrSF"] + d["2ndFlrSF"]
    d["TotalBath"] = (d["FullBath"] + 0.5 * d["HalfBath"]
                      + d["BsmtFullBath"] + 0.5 * d["BsmtHalfBath"])
    d["TotalPorch"] = (d["OpenPorchSF"] + d["EnclosedPorch"]
                       + d["3SsnPorch"] + d["ScreenPorch"])
    d["HouseAge"] = d["YrSold"] - d["YearBuilt"]
    d["RemodAge"] = d["YrSold"] - d["YearRemodAdd"]
    d["HasPool"] = int(d["PoolArea"] > 0)
    d["HasGarage"] = int(d["GarageArea"] > 0)
    d["Has2ndFloor"] = int(d["2ndFlrSF"] > 0)
    d["HasFireplace"] = int(d["Fireplaces"] > 0)
    d["OverallQual_TotalSF"] = d["OverallQual"] * d["TotalSF"]

    X_new = pd.DataFrame([d])
    for col in feature_cols:
        if col not in X_new.columns:
            X_new[col] = 0
    X_new = X_new[feature_cols].astype(float)

    return float(np.expm1(model.predict(scaler.transform(X_new))[0]))


house = {
    "OverallQual": 9, "OverallCond": 8, "GrLivArea": 2800,
    "TotalBsmtSF": 1500, "1stFlrSF": 1500, "2ndFlrSF": 1300,
    "YearBuilt": 2008, "YearRemodAdd": 2008, "YrSold": 2010,
    "GarageArea": 600, "GarageCars": 3,
    "FullBath": 3, "HalfBath": 1, "BsmtFullBath": 0, "BsmtHalfBath": 0,
    "Fireplaces": 1, "PoolArea": 0,
    "OpenPorchSF": 30, "EnclosedPorch": 0, "3SsnPorch": 0, "ScreenPorch": 0,
}
print(f"${predict_price(house, model, scaler, feature_cols):,.0f}")   # -> $289,180
```

---

## 📁 Структура

```
module-2-house-prices/
├── README.md                        ← этот файл
├── notebook.ipynb                   ← полный отчёт (14 разделов)
├── requirements.txt
├── data/
│   ├── train.csv                    ← 1460 строк × 81 столбец, есть SalePrice
│   ├── test.csv                     ← 1459 строк × 80 столбцов
│   ├── submission.csv               ← предсказания для test.csv
│   └── house_prices_info.md         ← описание датасета
├── models/
│   ├── best_model.pkl               ← LassoCV (лучшая, R² = 0.9206)
│   ├── lr_model.pkl                 ← Linear Regression
│   ├── ridge_model.pkl              ← Ridge
│   ├── lasso_model.pkl              ← Lasso
│   ├── enet_model.pkl               ← ElasticNet
│   ├── lasso_cv_model.pkl           ← LassoCV
│   ├── ridge_cv_model.pkl           ← RidgeCV
│   ├── rf_model.pkl                 ← Random Forest (бонус)
│   ├── gb_model.pkl                 ← Gradient Boosting (бонус)
│   ├── scaler.pkl                   ← StandardScaler
│   ├── feature_cols.json            ← 238 признаков в правильном порядке
│   └── metrics.json                 ← метрики всех моделей + дата обучения
└── examples/
    ├── eda_plots.png                ← 6 графиков EDA
    ├── predictions_scatter.png      ← реальные vs предсказанные + остатки
    ├── residuals.png                ← гистограмма и Q-Q остатков
    └── ridge_coefficients.png       ← ТОП-20 коэффициентов Ridge
```

---

## ⚠️ Важные технические детали

### 1. Логарифмирование целевой

`SalePrice` имеет `skew = 1.883`. Модели обучаются на `log1p(SalePrice)`,
а предсказание возвращается через `expm1()`. После преобразования
`skew = 0.122` — распределение почти нормальное.

### 2. Порядок категорий при One-Hot

При `drop_first=True` `pandas` отбрасывает **первую** категорию, делая её
базовой. По умолчанию категории сортируются алфавитно, поэтому базовой для
`MSZoning` стала бы `C (all)` — зона, в которой всего **10 домов из 1460**.
Все коэффициенты считались бы относительно неё, что делает интерпретацию
бессмысленной.

**Решение:** категории упорядочены по частоте, базовая — самая
распространённая (`RL`, 1151 дом). Качество не меняется, но коэффициенты
становятся читаемыми.

### 3. Совместимость с pandas 3.x

В pandas 3.x строковые столбцы имеют `StringDtype`, а не `object`. Проверка
`df[col].dtype == object` не работает, и `median()` падает с
`TypeError: Cannot perform reduction 'median' with string dtype`.
В коде используется `pd.api.types.is_numeric_dtype()`.

---

## 📦 Данные

Источник: [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).
Датасет создан Дином Де Коком (2011) как замена Boston Housing; содержит
данные о домах в Эймсе, Айова (2006–2010).

Подробное описание столбцов, пропусков и типов —
в [`data/house_prices_info.md`](./data/house_prices_info.md).

---

## 🔧 Воспроизводимость

```bash
jupyter notebook notebook.ipynb
# или запустить целиком без открытия браузера:
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук выполняется из папки `module-2-house-prices/`, все пути относительные.
Полный прогон занимает около 40 секунд, из них большая часть — обучение
Random Forest и подбор alpha в LassoCV.
