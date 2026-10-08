# Lab 3 — регрессия Steel Industry `Usage_kWh`

Датасет: `data/raw/Steel_industry_data.csv` (15-минутные замеры за 2018 год). Цель — предсказать `Usage_kWh` по окну истории. Сравнение рекуррентных ячеек RNN / GRU / LSTM (+BiLSTM в коде) со скользящей кросс-валидацией по месяцам.

Запуски:

```bash
uv run lab_3            # EDA-визуализация датасета
uv run lab_3_recurrent  # одиночный прогон UsageModel
uv run lab_3_cv         # скользящая CV + ансамбль (основной результат)
```

## Файлы

| Файл | Назначение |
|---|---|
| `src/nn_from_scratch/lab3/model.py` | `UsageModel`: `RNN/GRU/LSTM/BiLSTM(input→hidden)` → конкат последнего входа (`skip_last_input`) → `Linear→tanh→Linear→1` + опциональный линейный residual |
| `src/nn_from_scratch/lab3/recurrent.py` | Ячейки `RNN`, `GRU`, `LSTM`, `BiLSTM` на `Linear`+`Tensor` |
| `src/nn_from_scratch/lab3/data.py` | `TimeSeriesDataset` (скользящее окно), `CircularTimeSeriesSplit`, `SequenceDataset` (готовые numpy-массивы для CV-цикла) |
| `src/nn_from_scratch/lab3/train.py` | Одиночное обучение `UsageModel`: Adam(lr=1e-3), MSE, clip 5.0, 40 эпох, patience 7 |
| `src/nn_from_scratch/lab3/cv.py` | Скользящая CV по месяцам, инженерия лагов (1/2/4/8/24/96/672) + roll mean/std + цикличные признаки, обучение rnn/gru/lstm на каждом фолде, взвешенный ансамбль `1/RMSE`, ROC по бинаризации `Usage > contract` |
| `src/nn_from_scratch/lab3/visualize.py` | EDA без обучения: агрегаты hourly/daily/monthly, plotly-панели + matplotlib-обзор |

## Лучший конфиг (победный прогон)

```bash
uv run lab_3_cv --data data/raw/Steel_industry_data.csv \
  --output-dir outputs/lab3_honest_rnn_gru_lstm_12fold \
  --train-months 11 --val-months 1 --step-months 1 --max-folds 12 \
  --models rnn gru lstm --context-length 8 --hidden-size 24 --mlp-size 64 \
  --epochs 20 --batch-size 1024 --lr 0.003 --patience 5 \
  --no-linear-residual --no-initialize-skip-linear --contract-kwh 150 --progress
```

## Лучшие метрики (`outputs/lab3_honest_rnn_gru_lstm_12fold/sliding_window_metrics_summary.csv`)

| Модель | MAE | RMSE | R² |
|---|---|---|---|
| **ensemble_weighted** | **1.864** | **2.864** | **0.99234** |
| ensemble_mean | 1.874 | 2.877 | 0.99227 |
| lstm | 2.022 | 2.993 | 0.99161 |
| rnn | 2.276 | 3.326 | 0.98964 |
| gru | 2.362 | 3.436 | 0.98897 |

Худший фолд взвешенного ансамбля — январь 2018 (R² 0.98965); все месяцы ≥ 0.9896.

## Графики (из победного прогона)

- `outputs/lab3_honest_rnn_gru_lstm_12fold/training_loss_curve.png` — loss по эпохам:

![loss](outputs/lab3_honest_rnn_gru_lstm_12fold/training_loss_curve.png)

- `outputs/lab3_honest_rnn_gru_lstm_12fold/roc_curve.png` — ROC high-load классификации (`Usage > contract`):

![roc](outputs/lab3_honest_rnn_gru_lstm_12fold/roc_curve.png)

- `outputs/lab3_honest_rnn_gru_lstm_12fold/sliding_window_predictions.html` — интерактивные предсказания по фолдам.
- `outputs/lab3_honest_rnn_gru_lstm_12fold/plots/` — per-fold кривые; `logs/` — history CSV каждого фолда.

Профили потребления (`plots/` победного прогона):

- средний `Usage_kWh` по датам:

![by-date](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/usage_by_date.png)

- средний `Usage_kWh` по месяцам:

![by-month](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/usage_by_month.png)

- средний `Usage_kWh` по часам суток:

![by-hour](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/usage_by_hour.png)

Предсказания каждой модели против реальных данных (весь год, склейка валидационных фолдов):

- RNN:

![rnn](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_rnn.png)

- GRU:

![gru](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_gru.png)

- LSTM:

![lstm](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_lstm.png)

- Взвешенный ансамбль:

![ens](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_ensemble_weighted.png)
