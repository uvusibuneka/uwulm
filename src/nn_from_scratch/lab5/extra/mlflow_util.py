


import os


class MlflowLogger:
    def __init__(self, experiment: str, run_name: str | None = None,
                 description: str | None = None, tracking_uri: str | None = None):
        self.enabled = False
        self.run = None
        self.experiment_name = experiment
        try:
            import mlflow
        except ImportError:
            print("[mlflow] пакет не установлен — логирование отключено", flush=True)
            return
        try:
            uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
            if uri:
                mlflow.set_tracking_uri(uri)

            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
            mlflow.set_experiment(experiment)
            self.run = mlflow.start_run(run_name=run_name, description=description)
            self.enabled = True
            print(f"[mlflow] run запущен: {experiment} / {run_name}", flush=True)
        except Exception as exc:
            print(f"[mlflow] запуск не удался ({exc!r}) — логирование отключено",
                  flush=True)

    def log_params(self, params: dict) -> None:
        if not self.enabled:
            return
        try:
            import mlflow
            clean = {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
                     for k, v in params.items()}
            mlflow.log_params(clean)
        except Exception:
            pass

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        if not self.enabled:
            return
        try:
            import mlflow
            mlflow.log_metric(key, float(value), step=step)
        except Exception:
            pass

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        for key, value in metrics.items():
            self.log_metric(key, value, step)

    def log_artifact(self, path) -> None:
        if not self.enabled:
            return
        try:
            import mlflow
            mlflow.log_artifact(str(path))
        except Exception as exc:
            print(f"[mlflow] артефакт не загружен ({exc!r})", flush=True)

    def log_text(self, text: str, artifact_file: str) -> None:
        if not self.enabled:
            return
        try:
            import mlflow
            mlflow.log_text(text, artifact_file)
        except Exception:
            pass

    def set_tag(self, key: str, value: str) -> None:
        if not self.enabled:
            return
        try:
            import mlflow
            mlflow.set_tag(key, value)
        except Exception:
            pass

    def end(self, status: str = "FINISHED") -> None:
        if not self.enabled:
            return
        try:
            import mlflow
            mlflow.end_run(status=status)
        except Exception:
            pass
