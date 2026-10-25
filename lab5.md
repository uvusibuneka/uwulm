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

## LM-этап: претрейн NanoGPT → LoRA «матерный попугай» → классификатор токсичности (2026-10-25)

Продолжение лабы: тот же корпус, но иная архитектура — самописный каузальный декодер на нашем autograd-ядре (`src/nn_from_scratch/lab5/nanogpt.py`, `nn.py` получил `causal=True`, RoPE уже был).

### Претрейн LM (`pretrain_lm.py`)

- Корпус «шире, матерный и не только»: 2ch/Пикабу (все 14k комментов, вес ×2) + Кинопоиск `blinoff/kinopoisk` (11.9k обзоров после фильтра, 2.5M токенов) + **ru-Wikipedia из готового датасета `wikimedia/wikipedia (20231101.ru)`, 30 000 статей = 28.5M токенов** (API-сэмплер остался фоллбэком; поток ограничен `--max-tokens 6_000_000`, перемешивание по документам).
- BPE: byte-level, `train_fast_bpe` (heap + инкрементальные счётчики, детерминированный tie-break), vocab_size 8192 → **actual 8194** (256 байт + 7935 мержей + `<bos>`/`<eot>`).
- Сервер (4×RTX 6000, cupy-cuda12x 14.2.0 backend через `get_array_backend`): d_model 256, 4 слоя, ctx 128, batch 32, **4000 шагов, 10,2k tok/s**.
- Кривая: loss 9.01 → 5.25@400 → 3.35@4000; **val loss 3.8582** (best, шаг ~3200) → перплексия exp(3.86)≈47.
- Артефакты (`outputs/lab5_lm/`): `bpe.json`, `config.json` (архитектура + фактический vocab), `best_ckpt.npz`, `ckpt.npz`, `log.csv`.
- Сэмплы: псевдо-энциклопедический стиль («… был перенесен в сан Исаакиевом…», русский «поэсмен, феодал, писатель»), грамматический скелет уже правильный, факты — шум. Ожидаемо для 4M параметров × 6M токенов.

### LoRA-файнтюн «матерный попугай» (`finetune_parrot.py`, `lora.py`)

- Только label=1 (4,826 токсичных комментов → 7,169 доков с QA-вариантами `Вопрос: … Ответ: …`, qa-share 0.5).
- LoRA r=8, alpha=16 на `Wq,Wk,Wv,Wo,fc1,fc2` (24 адаптера), тело заморожено; AdamW lr 1e-3 cosine, 1200 шагов.
- Результат: qa-сэмпл «Мать с ними же? - Новоку это ты думаешь? - А в Москве…», локальная демка: «Шоферка. Вто не вижу.», «Хевик мне» — тон 2ch/Пикабу прилетел (короткие, нервные, с обрывками лексики корпуса), что и есть цель «попугая».
- Артефакты (`outputs/lab5_parrot/`): `lora.npz` (1.2 МБ), `adapter_paths.json` (24 пути), `config.json`.

### Классификатор токсичности на предобученном трансформере (`lm_classifier.py`)

- Backbone LM → mean-pool реальных позиций (правый паддинг корректен по построению: causal-attention не видит «будущее») → Linear(d_model→2); полный finetune тела lr 1e-4, голова ×5 быстрее; стратифицированный 85/15 сплит.
- **Val: F1 toxiс = 0.8412, accuracy 0.8918** (порог 0.45, confusion tp=620 fp=130 fn=104 tn=1308) против 0.808 у старого MLP+NB-бейзлайна — **+3.3 п.п. F1 от переноса с LM-претрейна**. Time 609 c на RTX 6000.
- Артефакты (`outputs/lab5_lm_clf/`): `best_ckpt.npz` (+`.json` с метриками), `ckpt.npz`, `config.json`, `log.csv`, `metrics.json`.

### Эксплуатационные заметки (cupy + сервер)

- Ключевой класс багов при переходе numpy→cupy: неявные `np.asarray(cupy_array)` и `param.data[...] = numpy_array` — в LM-коде вычищено через `backend.to_numpy()` / `xp.asarray()` (`lm_generate`, `finetune_parrot.load_base`, `chat`, `lora.state`, `lm_classifier`).
- Wikipedia API: нужен User-Agent (403), ограничение частоты (429) → переиспользование rejection-limit'а: `fetch_wikipedia_hf` (готовый датасет, стриминг) как основной, API с ретраями/бэкоффом — фоллбэк.
- Демо: `PYTHONPATH=src python3 -m nn_fromscratch.lab5.chat --lm-dir outputs/lab5_lm --lora outputs/lab5_parrot --mode qa` / `--mode chat` / `--rollback`. Мат выводится как есть (осознанное решение постановки задачи).
