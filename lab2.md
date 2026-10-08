# Lab 2 — CNN-классификация MNIST

Датасет: MNIST (`data/raw/train-images-idx3-ubyte.gz`, `t10k-...`), 28×28, 10 классов. Сплит 70/30 стратифицированный, пиксели `/255`.

Запуск:

```bash
uv run lab_2 --output-dir outputs/lab2_mnist
```

Артефакты в `outputs/lab2_mnist/`: `loss_curve.png`, `confusion_matrix.png`, `roc_curve.png`, `tsne_3d.html`, `tsne_2d.png`, `metrics.json`, `mnist_cnn_model.npz`, `training_log.csv`.

## Файлы

| Файл | Назначение |
|---|---|
| `src/nn_from_scratch/lab2/model.py` | `MNISTModel`: `Conv2d(k=5) → MaxPool(2) → Conv2d(k=3) → MaxPool(2) → Linear(25→128) → Sigmoid → Linear(128→10)`; `_features`/`embed` отдают 128-d эмбеддинг для t-SNE |
| `src/nn_from_scratch/lab2/train.py` | Обучение (SGD + `CrossEntropyLoss`, early stopping по `patience`/`target-loss`), оценка (confusion matrix, per-class report, one-vs-rest ROC/AUC), собственный numpy t-SNE + `plot_tsne_3d`, разбор ошибок t-SNE |
| `src/nn_from_scratch/lab2/data.py` | `MNISTDataset(TabularDataset)`, `read_idx`/`load_mnist` — чтение IDX-gzip в DataFrame с колонкой `class` |
| `src/nn_from_scratch/lab2/nn.py` | `Conv2d` (im2col через fancy-индексацию), `MaxPool2d` — единственные свёрточные слои проекта |

## Конфиг (дефолты CLI)

`epochs=30`, `batch_size=100`, `lr=0.05`, `target_loss=1e-4`, `patience=5`, `seed=42`, `tsne_max_points=3000`, `tsne_perplexity=30`.

## Лучшие метрики (`outputs/lab2_mnist/metrics.json`)

| Метрика | Значение |
|---|---|
| accuracy | 0.9556 |
| F1 macro / weighted | 0.9551 / 0.9555 |
| AUC macro | 0.9984 |

Худшие классы по F1: `9` — 0.9281, `3` — 0.9387, `8` — 0.9404. Топ путаницы: `4→9` (82), `5→3` (49), `9→4` (47). Лучший класс: `1` — 0.9801.

## Графики

- `outputs/lab2_mnist/loss_curve.png` — train/val loss по эпохам:

![loss](outputs/lab2_mnist/loss_curve.png)

- `outputs/lab2_mnist/roc_curve.png` — one-vs-rest ROC, AUC macro 0.9984:

![roc](outputs/lab2_mnist/roc_curve.png)

- `outputs/lab2_mnist/confusion_matrix.png` — матрица ошибок 10×10:

![cm](outputs/lab2_mnist/confusion_matrix.png)

- `outputs/lab2_mnist/tsne_3d.html` — интерактивный 3D t-SNE 128-d эмбеддингов (открыть в браузере).
- `outputs/lab2_mnist/tsne_2d.png` — двумерный t-SNE входных изображений (1500 точек):

![tsne2d](outputs/lab2_mnist/tsne_2d.png)
