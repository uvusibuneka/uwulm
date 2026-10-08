# Доступ к GPU-серверу (jlab-s367278)

## 1. SOCKS5-прокси (WSL)
Должен слушать `127.0.0.1:7777`. Проверка:
```bash
timeout 5 bash -c "</dev/tcp/127.0.0.1/7777" && echo "SOCKS OK" || echo "SOCKS DOWN"
```
Если DOWN, в WSL от root:
```bash
wsl -u root sh -lc "pkill -9 danted 2>/dev/null || true; /usr/sbin/danted -f /etc/danted.conf -D; ss -ltnp | grep 7777"
```
Если упал и VPN:
```bash
wsl -u root sh -lc "ps aux | grep openvpn | grep -v grep || /usr/sbin/openvpn --config /etc/openvpn/firefox/client.conf --daemon"
```

## 2. SSH (из WSL — НЕ через Windows-алиас)
Windows `ProxyCommand` с `C:\...` путями в WSL не работает. Ключ скопировать локально (на Windows-маунте права 0444, sshd его отвергнет):
```bash
mkdir -p ~/.ssh && cp /mnt/c/Users/kacha/.ssh/jupyterlab-s367278-id_ed25519 ~/.ssh/jlab_key && chmod 600 ~/.ssh/jlab_key
```
Подключение через `nc` как ProxyCommand:
```bash
ssh -o ProxyCommand="nc -X 5 -x 127.0.0.1:7777 %h %p" -i ~/.ssh/jlab_key -p 2219 jovyan@192.168.10.19 "hostname"
```
Шаблон для команд (таймаут обязателен, линк медленный):
```bash
timeout 60 ssh -o ProxyCommand="nc -X 5 -x 127.0.0.1:7777 %h %p" -i ~/.ssh/jlab_key -p 2219 jovyan@192.168.10.19 "<команда>"
```

## 3. На сервере
- Рабочий каталог: `/home/jovyan/workspace/uwulm_lab5_big` (код — `src/nn_from_scratch`, данные — `data/raw/`)
- Python ТОЛЬКО из venv: `/home/jovyan/workspace/scd/.venv/bin/python` (3.12, есть cupy 14.x, pandas, sklearn)
- Пакет не установлен в venv → запускать с `PYTHONPATH=/home/jovyan/workspace/uwulm_lab5_big/src`
- GPU: 4× Quadro RTX 6000 24 ГБ. Свободные смотреть так:
```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
```
- **Только ОДНА карта на запуск**: `CUDA_VISIBLE_DEVICES=2` (или другая свободная). Чужие процессы (особенно большой на GPU 0) не трогать.
- CuPy-бэкенд проекта: флаг `--array-backend cupy`; лимит пула: `--gpu-mem-limit-gb 10`
- Длительные прогоны: `setsid nohup ... > <log> 2>&1 < /dev/null &`, прогресс — `grep -E '^epoch=' <log>`

## 4. Синк кода (локально → сервер)
```bash
tar czf - src/nn_from_scratch | ssh -o ProxyCommand="nc -X 5 -x 127.0.0.1:7777 %h %p" -i ~/.ssh/jlab_key -p 2219 jovyan@192.168.10.19 "tar xzf - -C /home/jovyan/workspace/uwulm_lab5_big"
```
Закачка артефактов (сервер → локально), по одному файлу (многофайловый scp виснет):
```bash
scp -o ProxyCommand="nc -X 5 -x 127.0.0.1:7777 %h %p" -i ~/.ssh/jlab_key -P 2219 "jovyan@192.168.10.19:/path/file" ./local-path/
```

## 5. Память GPU — дисциплина (выучено болью)
- Глушить прогоны ТОЛЬКО graceful: найти pid через `nvidia-smi -i <N> --query-compute-apps=pid`, затем `kill -TERM <pid>` (не `kill -9`, не `pkill -f` по строке — она сматчит собственный shell).
- SIGKILL во время CUDA-вызова оставляет 18+ ГБ висеть за мёртвым pid; без sudo (`gpu-reset` недоступен) это не сбросить — только ждать, пока драйвер отпустит сам.
- В коде есть защита: graceful shutdown с сейвом `interrupted.npz` + `--gpu-mem-limit-gb`, рестарт — через `--init-model-path`.
