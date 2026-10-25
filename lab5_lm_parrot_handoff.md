# Handoff: LM-претрейн NanoGPT + LoRA «матерный попугай»

> Саммари для продолжения работы в новом чате. Дата: 2026-10-24.
> Контекст: репозиторий `uwulm` (mini-llm-obsidian-vault), самописный autograd-фреймворк NumPy/CuPy (backend через `get_array_module()`, `src/nn_from_scratch/core/backend.py`).

## 0. Статус

**Написан и проверен локально смоук-тестом весь код. Осталось: перенести на GPU-сервер, провести претрейн + LoRA-файнтюн, забрать артефакты, демка чата локально, прогнать старые тесты репо, коммит.**

Смоук-тест (локально, CPU, крошечная модель d_model=32/2 слоя/vocab 702/jеньков BPE 444 мержа) прошёл полностью:
- pretrain loss 6.97 → 4.0 за 20 шагов;
- LoRA loss падает, замороженные градиенты обнуляются;
- генерация декодируется (текст мусорный — ожидаемо для игрушки).

## 1. Задача (постановка пользователя)

1. «Более широкий корпус» русского текста («матерный и не только») для предтрейна трансформера в стиле nanogpt, next-token prediction — **дополнив существующий** `lab5/nanogpt.py`.
2. Трансферно (LoRA, без сторонних библиотек) файнтюн на датасете токсичных комментариев 2ch/Пикабу → «матерный попугай».
3. Чат с двумя режимами: свободное дополнение (chat) + вопрос-ответ (qa).
4. Выбор пользователя: корпус = 2ch/Пикабу **+ ru-Wiki­pedia + Кинопоиск (blinoff/kinopoisk)**; файнтюн **только label=1** (токсичные); мат в чате **выводить как есть**; обучение — **на удалённом GPU-сервере, «работай столько, сколько нужно»** (ssh `jlab-s367278`).

## 2. Железо/среда

- Локально: WSL, CPU, ~2 ГБ RAM, python 3.12, numpy 2.5.3, cupy нет.
- Сервер: подключение **только через Windows ssh.exe** (WSL-ssh напрямую к 192.168.10.19 не достучался):
  ```
  /mnt/c/WINDOWS/System32/OpenSSH/ssh.exe -F "C:/Users/kacha/.ssh/config" -o BatchMode=yes jlab-s367278 "<команда>"
  ```
  Конфиг на Windows-стороне: Host jlab-s367278 → 192.168.10.19:2219, user `jovyan`, ключ `C:/Users/kacha/.ssh/jupyterlab-s367278-id_ed25519`, ProxyCommand `ssh_socks_proxy.py` (там же в `C:/Users/kacha/.ssh/config`).
- Сервер: python 3.10.12, numpy 2.2.6, **pandas — проверить** (`python3 -c "import pandas"`; если нет → `python3 -m pip install --user pandas`). Интернет на сервере есть. 80 ядер CPU, RAM огромная, диск `/` 7 ГБ свободно (файлы держать компактно).
- GPU: 4× Quadro RTX 6000 24ГБ. **cupy установлен user-level: `pip install --user cupy-cuda12x` → cupy 14.2.0 OK** (cupy-cuda11x не заработал — нет libnvrtc.so.11.2). Из ssh-сессии `nvidia-smi` работает, `getDeviceCount()==4`.

## 3. Что уже сделано в коде (всё коммитить, изменения не закоммичены)

### `src/nn_from_scratch/core/autograd.py` (политика mixed precision из прошлой задачи + правки под LM)
- `Tensor.data` хранит dtype как передан (fp16/32/64), не-плавающие → fp32; `Tensor.grad` — **всегда fp32**.
- `__matmul__`: fp32-аккумулятор для fp16/fp32 (fp64 — нативно).
- `exp/log/sum/tanh` считают в fp32 (fp64 — нативно); `exp/log` возвращают fp32 для fp16-входа (как torch.autocast).
- Скаляры не повышают dtype (`loss * Tensor(S)` сохраняет формат) — критично для loss scaling.
- `to(dtype)/float()/half()` (каст внутри графа).
- Модули-хелперы: `_compute_dtype`, `_grad_operand`, `_binary_out_dtype`.
- `CrossEntropyLoss.forward`: добавлено `target = xp.asarray(target, dtype=int)` — cupy-совместимость (индексация `(rows, target)`).

### `src/nn_from_scratch/lab5/nn.py`
- `TransformerBlock(..., causal=False)` — добавлен параметр `causal`, передаётся в attention (LM требует причинного внимания; дефолт False сохраняет поведение классификатора).

### `src/nn_from_scratch/lab5/nanogpt.py`
- Старый MLP-класс переименован в `NanoGPTMLP` (логика не тронута).
- **`NanoGPT` — новый декодер-трансформер**: TokenEmbedding → N×TransformerBlock(causal=True, RoPE) → LayerNorm → tied lm_head (`h @ embedding.W.transpose(1,0)`, tie_weights опция). `forward([B,T])→[B,T,V]`, позиция t предсказывает токен t+1.

### `src/nn_from_scratch/lab5/lm_corpus.py` (новый)
- Сборка корпуса: `build_comments_corpus` (все 14k комментов, дедуп, clean_doc), `fetch_wikipedia_ru` (API random pages, 20/запрос, ThreadPool, фильтр кириллицы ≥0.6, длина ≥400), `fetch_kinopoisk` (HF `blinoff/kinopoisk`, файл `kinopoisk.jsonl` ~142MB, кэш в `data/lm_corpus/kinopoisk.jsonl`). Формат файла: документы через `\n<eot>\n`.
- **`train_fast_bpe(text, vocab_size, min_frequency)`** — эффективный BPE-тренер (уникальные слова+частоты, инкрементальные счётчики пар, heap с ленивой инвалидацией, tie-break детерминированный (count, pair)). Заполняет объект `ByteLevelBPE` (bpe.py не тронут) и вызывает `_register_special_tokens()`. Спец-токены: **`<eot>`, `<bos>`**.
- `encode_corpus` — параллельное кодирование (ProcessPool, шардирование по документам, `BOS doc EOT` на каждый док).
- **Исправленные баги**: `words` должны быть `tuple(chunk.encode("utf-8"))` (были строки из Counter — TypeError '<' int vs str). Спецы дают фактический vocab = 256+merges+2 → модель должна строиться на `bpe.actual_vocab_size`, а не запрошенном.

### `src/nn_from_scratch/lab5/lm_generate.py` (новый)
- `generate(model, prompt_tokens, max_new_tokens, temperature, top_k, eot_id, rng)` — авторегрессивная генерация (окно = последние context_length токенов, полный forward на шаг, граф отбрасывается).
- `sample_next` (temperature/top-k), `load_bpe_cached`, `bos_id_of/eot_id_of`, `generate_text`.

### `src/nn_from_scratch/lab5/lora.py` (новый)
- `LoRALinear(base Linear, rank, alpha)`: `x@base.W^T + scale*(x@A^T)@B^T`, A~N(0,1/in), B=0. Градиент считается и на замороженный путь — в файнтюне замороженные `.grad` обнуляются после backward (`frozen_parameters`).
- `attach_lora(model, rank, alpha, target_attrs=("Wq","Wk","Wv","Wo","fc1","fc2"))` — заменяет Linear по путям `blocks.<i>.attn_layer.Wq` и т.п.; возвращает {path: LoRALinear}.
- `lora_parameters`, `frozen_parameters`, `save_lora` (npz, через `to_numpy`), `save_lora_paths` (json), `load_lora_into_model`.

### `src/nn_from_scratch/lab5/pretrain_lm.py` (новый CLI)
- Поток: ensure_corpus → train_fast_bpe (в `outputs/lab5_lm/bpe.json`, семпл ~4М символов) → per-source encode (кэш `data/lm_corpus/<name>_tokens.npy` + json с mtime/size) → сборка стрима (разбивка по `<eot>`, веса sources, шаффл, кап `--max-tokens`; default: comments×2, kinopoisk×1, wiki×1, 6М токенов) → train/val 98/2.
- Обучение: AdamW(из core.optimizers), warmup+cosine (lr 3e-3→3e-4, warmup 100), grad-clip 1.0 по глобальной норме, CE на `logits.reshape(-1, V)`; батч = случайные окна стрима.
- Лог каждые 50 шагов, сэмпл-генерация + val loss + ckpt каждые `--sample-every 400`; Ctrl+C saves `ckpt.npz`; артефакты: `config.json` (архитектура, включая **actual** vocab_size), `ckpt.npz`, `best_ckpt.npz` (по val), `log.csv`.
- Дефолты архитектуры: d_model 256, heads 4, layers 4, d_ff 1024, context 128, batch 32, steps 4000, vocab-size 8192 (в реально строится `bpe.actual_vocab_size`).

### `src/nn_from_scratch/lab5/finetune_parrot.py` (новый CLI)
- Загружает base (`--base outputs/lab5_lm`: config.json + best_ckpt.npz/ckpt.npz + bpe.json), замораживает; прикрепляет LoRA (r=8, alpha=16).
- Данные: **только label==1** (4826 комментов, ~682k символов) — `--source toxic|all`; каждому комменту добавляется QA-вариант с долей `--qa-share 0.5`: `Вопрос: {шаблон из Q_TEMPLATES} Ответ: {комментарий}` (16 шаблонов).
- Обучаются **только адаптеры** (AdamW lr 1e-3, wd=0, cosine 1200 шагов). Шаг: backward → обнулить grad у frozen → clip → step.
- Артефакты `outputs/lab5_parrot/`: `lora.npz` (упорядочено по путям), `adapter_paths.json`, `config.json`, `log.csv`; сэмплы QA каждые 300 шагов.

### `src/nn_from_scratch/lab5/chat.py` (новый CLI)
- `--lm-dir outputs/lab5_lm --lora outputs/lab5_parrot --mode qa|chat --temperature 0.85 --top-k 50 --max-new-tokens 96 --rollback` (rollback = без LoRA).
- Режим qa: промпт `Вопрос: {user} Ответ:`; chat: дополнение реплики после `<bos>`.
- Команды: `/mode qa|chat`, `/temp x`, `/topk k`, `/exit`. Мат выводится как есть (выбор пользователя).

### Из прошлой сессии (уже в репо, не трогаем)
- `lab5/amp.py` — torch-подобный AMP (autocast+GradScaler, master fp32) на нашем Tensor; 5 приёмочных тестов в `__main__` зелёные. LM обучается в fp32 — AMP не задействован.

## 4. Факты о данных

- `data/raw/russian_comments_from_2ch_pikabu.csv`: 14412 строк, колонки `comment, toxic, translated`; toxic: 9586 : 4826; суммарно 2.54М символов, токсичных 682k. `load_toxic_comments` (data.py) сам формирует text/label.
- Википедия ru: API `https://ru.wikipedia.org/w/api.php?action=query&format=json&generator=random&grnnamespace=0&grnlimit=20&grnfilterredir=nonredirects&prop=extracts&explaintext=1` — работает и локально и на сервере.
- Кинопоиск: референс `https://huggingface.co/datasets/blinoff/kinopoisk/resolve/main/kinopoisk.jsonl` (142MB; поля content/grade10/movie_name; ~48k обзоров).
- BPE rounding: vocab_size=8192 → 7936 мержей + 2 спец-токена → actual 8194.

## 5. План продолжения (следующая сессия)

1. **Локально прогнать старые тесты** после правок nn.py/autograd.py: `PYTHONPATH=src pytest tests/test_tensor.py tests/test_optimizers_vs_torch.py -q` (29 passed было до правки causal; после — перепроверить).
2. **Перенос на сервер** (scp.exe из WSLcwd на C: работает с Windows-путями):
   ```
   tar czf /tmp/uwulm_code.tgz src data/raw/russian_comments_from_2ch_pikabu.csv
   cp /tmp/uwulm_code.tgz .   # чтобы путь был C:/...
   /mnt/c/WINDOWS/System32/OpenSSH/scp.exe -F "C:/Users/kacha/.ssh/config" uwulm_code.tgz jlab-s367278:~/workspace/
   # на сервере: mkdir -p ~/workspace/uwulm && tar xzf ~/workspace/uwulm_code.tgz -C ~/workspace/uwulm
   ```
   (проверить на сервере `import pandas`, при необходимости `pip install --user pandas`).
3. **Фетч корпуса и претрейн на GPU** (долгая задача — `nohup` + опрос лога):
   ```
   ssh.exe ... jlab-s367278 "cd ~/workspace/uwulm && nohup python3 -m nn_from_scratch.lab5.pretrain_lm \
     --array-backend cupy --workers 32 --steps 4000 > pretrain.log 2>&1 &"
   # поллинг: tail -50 pretrain.log
   ```
   Оптимизировать steps по скорости (tok/s в логе); целевой train loss ~4.5–5.5 (ln(8192)=9.0 старт). Если cupy-путь упадёт на какой-то операции — фоллбэк `--array-backend numpy` (80 ядер, sgemm).
4. **LoRA-файнтюн**: `python3 -m nn_from_scratch.lab5.finetune_parrot --base outputs/lab5_lm --array-backend cupy --steps 1200` (loss ~лезет вниз; сэмплы QA по пути).
5. **Забрать артефакты** (scp.exe в обратную сторону): `lab5_lm/{bpe.json,config.json,ckpt.npz,best_ckpt.npz}`, `lab5_parrot/{lora.npz,config.json,adapter_paths.json}` → локально `outputs/...`.
6. **Демка чата локально**: `PYTHONPATH=src python3 -m nn_from_scratch.lab5.chat --lm-dir outputs/lab5_lm --lora outputs/lab5_parrot --mode qa` (и `--mode chat`, и `--rollback` для сравнения).
7. Обновить `lab5.md` (раздел про LM-этап), закоммитить.

## 6. Известные риски/нюансы

- **cupy-путь**: все операторы Tensor уже прошли cupy; в LM-коде везде `get_array_module()`. Индексация токен-эмбеддинга `W[idx]` — cupy-advanced-indexing через наш `__getitem__` — ок (smoke был numpy-только; на сервере впервые про cupy — если что-то падает, смотреть индексацию/`asarray`).
- `sample_batch` в pretrain рандомит из потока (не доки!) — кросс-документные окна это норм для LM.
- В `finetune_parrot` окна сэмплит per-doc (короткие доки зацикливаются) —fine.
- `generate()` на каждый токен полный forward — в чате приемлемо (REPL), скорость ~ десятки ms.
- Порядок `model.parameters()` детерминирован конструктором — save/load совместимы только при одинаковой архитектуре (config.json хранит всё).
- LoRA-сохранение/загрузка сопоставляют индексы `sorted(attached.items())` — при одинаковом `targets` порядок совпадает.
- Сервер: диск / на 87% — не хранить корпуса дважды; kinopoisk.jsonl 142MB можно удалить после извлечения.
- Мат в генерации — ожидаемое поведение попугая (данные пользователя ТОЛЬКО label=1); в мою переписку выводить нейтрально-минимальные сэмплы.
- Мелочи кода: в `chat.py` есть неиспользуемый `get_array_module` import; в `finetune_parrot` потеря `interrupt_gracefully`... в `pretrain_lm` Ctrl+C путь дублирует save (безвредно). Почистить по желанию.
