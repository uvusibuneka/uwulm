# Lab 5 — токсичность комментариев (Transformer Encoder)

Датасет: `data/raw/russian_comments_from_2ch_pikabu.csv` — 14 412 строк (`comment`, `toxic`, `translated`). Модель: Transformer Encoder only (`TokenEmbedding → 4×TransformerBlock → LayerNorm → meanmax-пулинг + JK-concat → Linear-GELU-Linear`), весь код — свой автоград на numpy/CuPy, без `torch.nn`.

Запуск (победный):

```bash
uv run lab_5 --data data/raw/russian_comments_from_2ch_pikabu.csv \
  --output-dir outputs/lab5_4l_word_nb \
  --deduplicate max --epochs 30 --batch-size 128 --max-length 48 \
  --d-model 32 --d-ff 64 --heads 4 --layers 4 --pooling meanmax --jk concat \
  --text-features --tfidf-features --nb-features \
  --scheduler cosine --warmup-epochs 2 --lr 8e-05 --min-lr 3e-06 --dropout 0.04 \
  --patience 10 --threshold-grid-size 181 --seed 42 --array-backend cupy
```

## Файлы

| Файл | Назначение |
|---|---|
| `src/nn_from_scratch/lab5/model.py` | `ToxicTransformer`: эмбеддинги + RoPE, блоки, пулинг `meanmax`, JK-concat, ручные признаки, голова |
| `src/nn_from_scratch/lab5/nn.py` | Слои: `TokenEmbedding`, `PositionalEncoding`, `RoPE`, `MultiheadAttention`, `FFN`, `TransformerBlock`, `BidirectionalTransformerBlock`, `LayerNorm`, `Dropout`, `GELU`, `SoftMax`, `Sequential`, `Residual` |
| `src/nn_from_scratch/lab5/train.py` | Обучение: CE/focal с весами классов, oversample, contrastive pretrain, MLM/word pretrain, warmup+cosine, threshold по val-F1, early stopping, чекпоинты, graceful shutdown |
| `src/nn_from_scratch/lab5/data.py` | Токенизация, нормализация, 14 ручных фичей, TF-IDF агрегаты (6), NB log-count ratios (4), аугментации, `Vocabulary`, `ToxicCommentsDataset`, дедуп |
| `src/nn_from_scratch/lab5/bpe.py` | `ByteLevelBPE` (заготовка) |

## Конфиг

4 слоя / 4 головы / d-model 32 / d-ff 64, `meanmax` + `jk=concat`, 24 фичи (14+6+4, `nb.json`/`idf.json` в ране), дедуп `max`, 30 эпох, cosine + warmup 2, lr 8e-05, dropout 0.04, seed 42, CuPy на одной GPU.

## Метрики (`outputs/lab5_4l_word_nb/metrics.json`)

| Метрика | word+NB | char+NB |
|---|---|---|
| accuracy | 0.8700 | 0.8682 |
| precision / recall | 0.7998 / 0.8166 | 0.7957 / 0.8166 |
| **F1** | **0.8081** | **0.8060** |
| AUC | 0.9247 | 0.9216 |
| loss | 0.3610 | 0.3930 |
| threshold | 0.21 | 0.26 |
| val F1 (best) | 0.8292 @ ep.20 | 0.8238 @ ep.16 |

## Почему 24 фичи

Замер средних фичей по тестовым предсказаниям: `toxic_hits` (0.114 TP vs 0.027 TN), `caps_ratio` (0.075 TP vs 0.029 TN), `excl`, `digits`-маркер нейтральных. NB log-count ratios добавляют лексический сигнал напрямую. В сыром CSV 257 пар дубликатов (все размера 2), из них 43 с конфликтной разметкой — в победном прогоне схлопнуты режимом `max`.

## Графики

- `outputs/lab5_4l_word_nb/loss_curve.png`:

![loss](outputs/lab5_4l_word_nb/loss_curve.png)

- `outputs/lab5_4l_word_nb/roc_curve.png` (AUC 0.9247):

![roc](outputs/lab5_4l_word_nb/roc_curve.png)

- `outputs/lab5_4l_word_nb/confusion_matrix.png`:

![cm](outputs/lab5_4l_word_nb/confusion_matrix.png)

## Ландшафт ошибки

`outputs/lab5_4l_word_nb/loss_landscape.html` — интерактивный 3D-ландшафт train-loss вокруг лучшей точки (открыть в браузере; считается через `uv run lab_5_landscape --random-only`, 289 точек, фильтр-нормализованные направления по Goldstein, без GPU). Ландшафт мёртво-плоский: min 0.1083, max 0.1101, среднее 0.1090 на радиусе 1.0. Вывод: ниже в этой окрестности давить некуда — разрыв train 0.11 vs test 0.36 это generalization gap, а не недооптимизация. Дальше только обобщение: данные, аугментации, регуляризация.
