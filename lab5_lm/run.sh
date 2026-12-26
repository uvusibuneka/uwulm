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
while true; do
    gpu=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2 >= 15360 && $3 <= 10 && $2 > best {best=$2; gpu=$1} END {if (best) print gpu}')
    if [ -n "$gpu" ]; then
        export CUDA_VISIBLE_DEVICES="$gpu"
        echo "Selected GPU $gpu"
        exec python ~/workspace/uwulm_mlflow_exec.py python -u train.py
    fi
    sleep 60
done
