# Lab 3 — регрессия Steel Industry `Usage_kWh`

Датасет `data/raw/Steel_industry_data.csv` содержит 15-минутные замеры за 2018 год. Три рекуррентные модели (RNN/RMLP, GRU, LSTM) сравниваются по MSE, RMSE, MAE и R².

## Запуск

```bash
uv run lab_3
```

По умолчанию используются параметры лучшего сохраненного прогона: 12 фолдов, 11 обучающих месяцев, один валидационный месяц, окно длиной 8, 24 скрытых нейрона, MLP 64, Adam с lr 0.003, batch size 1024, 20 эпох и patience 5. Результаты нового прогона сохраняются в `outputs/lab3`. Ранее сохраненные результаты остаются в `outputs/lab3_honest_rnn_gru_lstm_12fold`.

`train.py` выполняет полный цикл от подготовки признаков до обучения, сравнения моделей и построения графиков. В `data.py` содержится датасет готовых последовательностей, в `recurrent.py` — реализация рекуррентных ячеек, в `model.py` — модель регрессии.

Используются лаги 1, 2, 4, 8, 24, 96, 672, скользящие средние и стандартные отклонения, циклические временные признаки и доступные измерения на текущем шаге. Нормализация вычисляется по обучающей части каждого фолда. Целевая величина текущего шага исключена из входных признаков. Круговая кросс-валидация оценивает восстановление `Usage_kWh` в выделенном месяце с использованием остальных месяцев, включая последующие, и не является тестом прогнозирования полностью неизвестного будущего периода. Взвешенный ансамбль использует обратные средние RMSE отдельных моделей на этих же фолдах.

## Сохраненные метрики 12-фолдового прогона

| Модель | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| ensemble_weighted | 1.864 | 8.473 | 2.864 | 0.99234 |
| ensemble_mean | 1.874 | 8.555 | 2.877 | 0.99227 |
| lstm | 2.022 | 9.239 | 2.993 | 0.99161 |
| rnn | 2.276 | 11.423 | 3.326 | 0.98964 |
| gru | 2.362 | 12.371 | 3.436 | 0.98897 |

LSTM дала самый низкий RMSE среди отдельных моделей. Взвешенный ансамбль снизил среднюю ошибку еще на 0.129 кВт·ч относительно LSTM.

## Артефакты

`sliding_window_metrics_summary.csv` содержит сводные метрики, `sliding_window_fold_metrics.csv` — результаты каждого фолда, `sliding_window_predictions.csv` — прогнозы, `sliding_window_predictions.html` — интерактивный график, `training_log.csv` — MSE по эпохам, `roc_curve.csv` — ROC для события `Usage_kWh > 150`. По каждому фолду сохраняются веса, история и кривые обучения в `models`, `logs` и `plots`.

Графики сохраненного прогона:

![loss](outputs/lab3_honest_rnn_gru_lstm_12fold/training_loss_curve.png)

![roc](outputs/lab3_honest_rnn_gru_lstm_12fold/roc_curve.png)

![by-date](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/usage_by_date.png)

![by-month](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/usage_by_month.png)

![by-hour](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/usage_by_hour.png)

![rnn](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_rnn.png)

![gru](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_gru.png)

![lstm](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_lstm.png)

![ens](outputs/lab3_honest_rnn_gru_lstm_12fold/plots/pred_vs_true_pred_ensemble_weighted.png)
