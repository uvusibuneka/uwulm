# Lab 2 — CNN-классификация MNIST

Датасет: MNIST (`data/raw/train-images-idx3-ubyte.gz`, `t10k-...`), 28×28, 10 классов. Сплит 70/30 стратифицированный, пиксели `/255`.

Запуск:

```bash
uv run lab_2
```

Артефакты в `plots/`: `loss_curve.png`, `confusion_matrix.png`, `roc_curve.png`, `tsne_3d.html`, `metrics.json`, `mnist_cnn_model.npz`, `training_log.csv`.

## Файлы

| Файл | Назначение |
|---|---|
| `src/nn_from_scratch/lab2/model.py` | `MNISTModel`: `Conv2d(k=5) → MaxPool(2) → Conv2d(k=3) → MaxPool(2) → Linear(25→128) → Sigmoid → Linear(128→10)`; `_features`/`embed` отдают 128-d эмбеддинг для t-SNE |
| `src/nn_from_scratch/lab2/train.py` | Обучение (SGD + `CrossEntropyLoss`, early stopping по `patience`/`target-loss`), оценка (confusion matrix, per-class report, one-vs-rest ROC/AUC), собственный numpy t-SNE + `plot_tsne_3d`, разбор ошибок t-SNE |
| `src/nn_from_scratch/lab2/data.py` | `MNISTDataset(TabularDataset)`, `read_idx`/`load_mnist` — чтение IDX-gzip в DataFrame с колонкой `class` |
| `src/nn_from_scratch/lab2/nn.py` | `Conv2d` (im2col через fancy-индексацию), `MaxPool2d` — единственные свёрточные слои проекта |

## Конфиг (дефолты CLI)

`epochs=30`, `batch_size=100`, `lr=0.05`, `target_loss=1e-4`, `patience=5`, `seed=42`, `tsne_max_points=3000`, `tsne_perplexity=30`.

## Лучшие метрики (`plots/metrics.json`)

| Метрика | Значение |
|---|---|
| accuracy | 0.9440 |
| F1 macro / weighted | 0.9434 / 0.9439 |
| AUC macro | 0.9975 |

Худшие классы по F1: `9` — 0.9106 (путается с `4`: 78 случаев `4→9`, 68 случаев `9→4`), `8` — 0.9253, `3` — 0.9288. Лучший класс: `1` — 0.9772.

## Графики

- `plots/loss_curve.png` — train/val loss по эпохам:

![loss](plots/loss_curve.png)

- `plots/roc_curve.png` — one-vs-rest ROC, AUC macro 0.9975:

![roc](plots/roc_curve.png)

- `plots/confusion_matrix.png` — матрица ошибок 10×10:

![cm](plots/confusion_matrix.png)

- `plots/tsne_3d.html` — интерактивный 3D t-SNE 128-d эмбеддингов (открыть в браузере).
- `plots/tsne_2d.png` — двумерный t-SNE входных изображений (1500 точек):

![tsne2d](plots/tsne_2d.png)
