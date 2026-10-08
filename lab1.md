# Lab 1 — бинарная классификация грибов

Датасет: UCI Mushroom (`data/raw/agaricus-lepiota.data`), 8124 объекта, 22 категориальных признака, метка `class`: `e` (съедобный) → 0, `p` (ядовитый) → 1. Сплит 70/30 стратифицированный. Категории кодируются OneHot без последней dummy-колонки.

Запуск:

```bash
uv run lab_1 hydra.run.dir=plots/lab1/hydra
```

Артефакты в `plots/lab1/`: `loss_curve.png`, `roc_curve.png`, `training_log.csv`, `mushroom_model.npz`, `metrics.json`.

## Файлы

| Файл | Назначение |
|---|---|
| `src/nn_from_scratch/lab1/model.py` | `Mushrooms` — MLP `Linear(in→256) → Sigmoid → Linear(256→2) → Sigmoid` |
| `src/nn_from_scratch/lab1/train.py` | Обучение: hydra-entrypoint, SGD + `CrossEntropyLoss`, 50 эпох, batch 32; функции `evaluate`, `mean_loss`, `plot_loss_curves`, `save_parameters/training_log/metrics` |
| `src/nn_from_scratch/lab1/data.py` | `MushroomDataset(TabularDataset)` — табличный датасет лабы |
| `src/nn_from_scratch/lab1/onehot.py` | `OneHotEncoding` — one-hot категориальных колонок с дропом последней категории |
| `src/nn_from_scratch/lab1/configs/config.yaml` | Шаблон hydra-конфига (`d_model: 256`) |

Примечание: `main(cfg)` принимает hydra-конфиг, но гиперпараметры (50 эпох, batch 32, `d_model=256`) зашиты в коде и из `cfg` не читаются.

## Конфиг (фактический, из кода)

`epochs=50`, `batch_size=32`, `d_model=256`, оптимизатор SGD, сплит `test_size=0.3`, `random_state=42`, стратификация по `class`. Метрики в обучении: Accuracy, Precision, Recall, F1, ROC-кривая.

## Метрики (`plots/lab1/metrics.json`)

| Метрика | Значение |
|---|---|
| Accuracy | 0.9660 |
| Precision | 0.9581 |
| Recall | 0.9719 |
| F1 | 0.9649 |

## Графики

- `plots/lab1/loss_curve.png` — train/val loss:

![loss](plots/lab1/loss_curve.png)

- `plots/lab1/roc_curve.png` — ROC-кривая:

![roc](plots/lab1/roc_curve.png)
