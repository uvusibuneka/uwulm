import os
import signal
import subprocess
import time
from pathlib import Path
import mlflow

pid = 2208953
proc = Path(f"/proc/{pid}")
while not Path("step-01000.pt").exists():
    if not proc.exists():
        raise RuntimeError("original trainer exited, inspect queue.log")
    time.sleep(2)

assert (proc / "cwd").resolve() == Path.cwd()
assert (proc / "fd/1").resolve() == Path("queue.log").resolve()
os.kill(pid, signal.SIGTERM)
while proc.exists():
    time.sleep(1)

client = mlflow.MlflowClient()
old = "f3b7deb99435469483377e27073d7203"
if client.get_run(old).info.status == "RUNNING":
    client.set_terminated(old, "KILLED")

for micro in [7, 6]:
    while True:
        free = int(subprocess.check_output(["nvidia-smi","-i","3","--query-gpu=memory.free","--format=csv,noheader,nounits"]))
        if free >= (16384 if micro == 7 else 13312):
            break
        time.sleep(20)
    print("Starting", micro, "free MiB", free, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="3", MICRO_BATCH=str(micro))
    with open(f"batch-{micro}.log","a") as out:
        result = subprocess.run(["python","-u","train_next.py"],env=env,stdout=out,stderr=subprocess.STDOUT)
    if result.returncode == 0:
        break
    tail = Path(f"batch-{micro}.log").read_text()[-4000:]
    if result.returncode != 75 and "out of memory" not in tail.lower():
        raise RuntimeError(tail[-500:])
