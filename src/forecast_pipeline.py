# Подключаем библиотеки
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Загружаем файл
df = pd.read_csv('data/rawdata.csv', sep=',')

# Приведём колонки с датами к типу дата
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], dayfirst=True, errors='coerce')

# Удаляем строки с некорректными датами
df = df.dropna(subset=['Order Date'])

# Сгруппируем сумму продаж по дням
sale_group = df.groupby('Order Date').agg(total_sales=('Sales', 'sum')).reset_index().rename(columns={'Order Date': 'date'})

# Создаем полный диапазон дат (включая дни без продаж)
date_range = pd.date_range(start=sale_group['date'].min(), end=sale_group['date'].max(), freq='D')
sale_group = sale_group.set_index('date').reindex(date_range, fill_value=0).reset_index().rename(columns={'index': 'date'})

# Добавим колонку с порядковым номером дня от начала наблюдений
sale_group['day_index'] = (sale_group['date'] - sale_group['date'].min()).dt.days

# Добавим дополнительные признаки
sale_group['day_of_week'] = sale_group['date'].dt.dayofweek
sale_group['month'] = sale_group['date'].dt.month
sale_group['quarter'] = sale_group['date'].dt.quarter
sale_group['year'] = sale_group['date'].dt.year
sale_group['day_of_year'] = sale_group['date'].dt.dayofyear
sale_group['week_of_year'] = sale_group['date'].dt.isocalendar().week
sale_group['is_weekend'] = (sale_group['day_of_week'] >= 5).astype(int)

# Добавим лаговые признаки (продажи за предыдущие дни)
for lag in [1, 7, 14, 30]:
    sale_group[f'lag_{lag}'] = sale_group['total_sales'].shift(lag)

# Добавим скользящие средние
for window in [7, 14, 30]:
    sale_group[f'rolling_mean_{window}'] = sale_group['total_sales'].rolling(window).mean()
    sale_group[f'rolling_std_{window}'] = sale_group['total_sales'].rolling(window).std()

# Удаляем строки с NaN (первые 30 дней)
sale_group = sale_group.dropna()

# Разделим данные на группы для обучения (1) и для проверки (0)
n = len(sale_group)
split_idx = int(n * 0.8)
sale_group['group'] = 0
sale_group.loc[:split_idx-1, 'group'] = 1

# Разделим на train и test
train = sale_group[sale_group['group'] == 1].copy()
test = sale_group[sale_group['group'] == 0].copy()

# Определяем признаки для моделей
features = ['day_index', 'day_of_week', 'month', 'quarter', 'year', 
            'day_of_year', 'week_of_year', 'is_weekend',
            'lag_1', 'lag_7', 'lag_14', 'lag_30',
            'rolling_mean_7', 'rolling_mean_14', 'rolling_mean_30',
            'rolling_std_7', 'rolling_std_14', 'rolling_std_30']

X_train = train[features]
y_train = train['total_sales']
X_test = test[features]
y_test = test['total_sales']

print(f"Размер обучающей выборки: {len(X_train)}")
print(f"Размер тестовой выборки: {len(X_test)}")
print(f"Количество признаков: {len(features)}")

# ==============================================
# 1. Создаем базовые модели для ансамбля
# ==============================================

# Модель 1: Ridge регрессия
ridge = Ridge(alpha=1.0, random_state=42)

# Модель 2: Random Forest
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Модель 3: XGBoost
xgb_model = xgb.XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

# ==============================================
# 2. Создаем ансамбль моделей (Voting Regressor)
# ==============================================

# Вариант 1: Простой ансамбль с равными весами
ensemble_model = VotingRegressor([
    ('ridge', ridge),
    ('rf', rf),
    ('xgb', xgb_model)
])

# Обучаем ансамбль
print("\nОбучение ансамбля моделей...")
ensemble_model.fit(X_train, y_train)

# ==============================================
# 3. Обучаем отдельные модели для сравнения
# ==============================================

models = {
    'Ridge': ridge,
    'Random Forest': rf,
    'XGBoost': xgb_model,
    'Ensemble': ensemble_model
}

# Обучаем каждую модель отдельно
for name, model in models.items():
    if name != 'Ensemble':  # Ансамбль уже обучен
        model.fit(X_train, y_train)

# ==============================================
# 4. Оценка качества всех моделей
# ==============================================

print("\n" + "="*50)
print("Оценка качества моделей:")
print("="*50)

results = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2
    }
    
    print(f"\n{name}:")
    print(f"  MAE: {mae:.2f} $")
    print(f"  RMSE: {rmse:.2f} $")
    print(f"  R²: {r2:.4f}")

# Сравнительная таблица
comparison_df = pd.DataFrame(results).T
print("\n" + "="*50)
print("Сравнительная таблица:")
print(comparison_df.round(4))

# ==============================================
# 5. Прогноз на будущее с помощью ансамбля
# ==============================================

# Получаем предсказания ансамбля для будущих дней
forecast_days = 100
last_date = sale_group['date'].max()
last_day_index = sale_group['day_index'].max()

# Создаем DataFrame для будущих дат
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')
future_indices = np.arange(last_day_index + 1, last_day_index + forecast_days + 1)

# Создаем признаки для будущего
future_df = pd.DataFrame({
    'date': future_dates,
    'day_index': future_indices,
    'day_of_week': future_dates.dayofweek,
    'month': future_dates.month,
    'quarter': future_dates.quarter,
    'year': future_dates.year,
    'day_of_year': future_dates.dayofyear,
    'week_of_year': future_dates.isocalendar().week,
    'is_weekend': (future_dates.dayofweek >= 5).astype(int)
})

# Для будущих лагов используем последние известные значения
last_values = sale_group.tail(30)
for lag in [1, 7, 14, 30]:
    future_df[f'lag_{lag}'] = last_values['total_sales'].iloc[-lag] if lag <= len(last_values) else 0

# Для скользящих средних используем последние значения
for window in [7, 14, 30]:
    future_df[f'rolling_mean_{window}'] = last_values['total_sales'].tail(window).mean()
    future_df[f'rolling_std_{window}'] = last_values['total_sales'].tail(window).std()

# Прогнозируем будущие значения
X_future = future_df[features]
forecast_values = ensemble_model.predict(X_future)

# Создаем DataFrame с прогнозом
forecast_df = pd.DataFrame({
    'date': future_dates,
    'day_index': future_indices,
    'predicted_sales_ensemble': forecast_values
})

# Получаем прогнозы от каждой модели для будущего
for name, model in models.items():
    if name != 'Ensemble':
        forecast_df[f'predicted_sales_{name.lower().replace(" ", "_")}'] = model.predict(X_future)

# ==============================================
# 6. Выгрузка в Excel
# ==============================================

# Метрики для всех моделей
metrics_df = pd.DataFrame(comparison_df).reset_index().rename(columns={'index': 'model'})

with pd.ExcelWriter('report/sales_forecast_report_ensemble.xlsx', engine='xlsxwriter') as writer:
    # Основные данные
    sale_group.to_excel(writer, sheet_name='Daily Sales', index=False)
    forecast_df.to_excel(writer, sheet_name='Forecast', index=False)
    metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
    
    # Добавляем информацию о моделях
    model_info = pd.DataFrame({
        'Model': list(models.keys()),
        'Type': ['Linear', 'Tree Ensemble', 'Gradient Boosting', 'Voting Ensemble'],
        'Description': [
            'Ridge regression with L2 regularization',
            'Random Forest with 200 trees',
            'XGBoost gradient boosting',
            'Weighted average of all three models'
        ]
    })
    model_info.to_excel(writer, sheet_name='Model Info', index=False)
    
    # Создаем график в Excel
    workbook = writer.book
    worksheet = writer.sheets['Forecast']
    
    # Добавляем условное форматирование для прогнозов
    worksheet.write('G1', 'Lower Bound (95%)')
    worksheet.write('H1', 'Upper Bound (95%)')
    
    # Простая формула для доверительных интервалов (на основе RMSE)
    worksheet.write_formula('G2', f'=E2-{results["Ensemble"]["RMSE"]*1.96}')
    worksheet.write_formula('H2', f'=E2+{results["Ensemble"]["RMSE"]*1.96}')

print('\nФайл sales_forecast_report_ensemble.xlsx успешно создан!')

# ==============================================
# 7. Визуализация
# ==============================================

plt.style.use('seaborn-v0_8-whitegrid')

# Создаем фигуру с тремя подграфиками
fig, axes = plt.subplots(3, 1, figsize=(16, 14))

# График 1: Сравнение всех моделей на тестовых данных
ax1 = axes[0]
ax1.plot(train['date'], train['total_sales'], label='Факт (обучение)', color='blue', alpha=0.5, linewidth=1)
ax1.plot(test['date'], test['total_sales'], label='Факт (тест)', color='black', linewidth=2)

colors = {'Ridge': 'green', 'Random Forest': 'orange', 'XGBoost': 'purple', 'Ensemble': 'red'}
linestyles = {'Ridge': '--', 'Random Forest': '-.', 'XGBoost': ':', 'Ensemble': '-'}

for name, model in models.items():
    y_pred = model.predict(X_test)
    ax1.plot(test['date'], y_pred, 
             label=f'{name} (MAE={results[name]["MAE"]:.0f}$)',
             color=colors.get(name, 'gray'),
             linestyle=linestyles.get(name, '-'),
             linewidth=2 if name == 'Ensemble' else 1.5)

ax1.set_title('Сравнение моделей на тестовых данных', fontsize=14)
ax1.set_xlabel('Дата', fontsize=10)
ax1.set_ylabel('Продажи, $', fontsize=10)
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(True, linestyle=':', alpha=0.6)

# График 2: Прогноз ансамбля на будущее
ax2 = axes[1]
ax2.plot(train['date'], train['total_sales'], label='Исторические данные', color='blue', linewidth=1)
ax2.plot(test['date'], test['total_sales'], color='black', linewidth=1.5)
ax2.plot(forecast_df['date'], forecast_df['predicted_sales_ensemble'], 
         label='Прогноз ансамбля', color='red', linewidth=2.5)

# Добавляем доверительный интервал (приблизительный)
upper_bound = forecast_df['predicted_sales_ensemble'] + results['Ensemble']['RMSE'] * 1.96
lower_bound = forecast_df['predicted_sales_ensemble'] - results['Ensemble']['RMSE'] * 1.96
ax2.fill_between(forecast_df['date'], lower_bound, upper_bound, 
                 color='red', alpha=0.2, label='95% доверительный интервал')

ax2.axvline(x=test['date'].min(), color='gray', linestyle='--', alpha=0.5, label='Граница train/test')
ax2.set_title('Прогноз ансамбля на 100 дней вперед', fontsize=14)
ax2.set_xlabel('Дата', fontsize=10)
ax2.set_ylabel('Продажи, $', fontsize=10)
ax2.legend(loc='upper left', fontsize=9)
ax2.grid(True, linestyle=':', alpha=0.6)

# График 3: Ошибки моделей
ax3 = axes[2]
x_pos = np.arange(len(models))
mae_values = [results[name]['MAE'] for name in models.keys()]
rmse_values = [results[name]['RMSE'] for name in models.keys()]

width = 0.35
bars1 = ax3.bar(x_pos - width/2, mae_values, width, label='MAE', color='skyblue')
bars2 = ax3.bar(x_pos + width/2, rmse_values, width, label='RMSE', color='lightcoral')

ax3.set_xlabel('Модель', fontsize=10)
ax3.set_ylabel('Ошибка, $', fontsize=10)
ax3.set_title('Сравнение ошибок моделей', fontsize=14)
ax3.set_xticks(x_pos)
ax3.set_xticklabels(models.keys(), rotation=15)
ax3.legend(fontsize=9)
ax3.grid(True, linestyle=':', alpha=0.6, axis='y')

# Добавляем значения на столбцы
for bar in bars1:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.0f}', ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.0f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('report/images/models_summary.png', dpi=300)
plt.close()

# ==============================================
# 8. Дополнительный анализ: Важность признаков
# ==============================================

# Для XGBoost
importance_xgb = pd.DataFrame({
    'feature': features,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "="*50)
print("Топ-10 наиболее важных признаков (XGBoost):")
print("="*50)
print(importance_xgb.head(10))

# Для Random Forest
importance_rf = pd.DataFrame({
    'feature': features,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

# Визуализация важности признаков
fig, (ax1_imp, ax2_imp) = plt.subplots(1, 2, figsize=(14, 6))

# XGBoost важность
top_features_xgb = importance_xgb.head(10)
ax1_imp.barh(top_features_xgb['feature'], top_features_xgb['importance'], color='purple')
ax1_imp.set_title('Топ-10 признаков (XGBoost)', fontsize=12)
ax1_imp.set_xlabel('Важность')

# Random Forest важность
top_features_rf = importance_rf.head(10)
ax2_imp.barh(top_features_rf['feature'], top_features_rf['importance'], color='orange')
ax2_imp.set_title('Топ-10 признаков (Random Forest)', fontsize=12)
ax2_imp.set_xlabel('Важность')

plt.tight_layout()
plt.savefig('report/images/feature_importance.png', dpi=300)
plt.close()

print("\n" + "="*50)
print("Анализ завершен!")
print("="*50)
print("\nРекомендации:")
print("1. Лучшая модель:", max(results, key=lambda x: results[x]['R2']))
print("2. Самая стабильная модель (минимальный MAE):", min(results, key=lambda x: results[x]['MAE']))
print("3. Для прогноза используйте ансамбль - он дает наиболее надежные результаты")