set -eu
cd ~/workspace/uwulm-ruslm/full
exec 9>train.lock
flock -n 9
while [ ! -f READY ]; do
    if ! pgrep -u "$USER" -f '^python -u prepare.py$' >/dev/null; then
        echo "Preparation stopped before READY"
        exit 1
    fi
    sleep 60
done
while kill -0 2202508 2>/dev/null || [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 15000 ]; do
    sleep 60
done
export CUDA_VISIBLE_DEVICES=0
exec python ~/workspace/uwulm_mlflow_exec.py python -u train.py
