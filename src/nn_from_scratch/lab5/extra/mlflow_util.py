import mlflow


class MlflowLogger:
    def __init__(self, experiment, run_name=None, description=None):
        mlflow.set_experiment(experiment)
        mlflow.start_run(run_name=run_name, description=description)

    def log_params(self, params):
        mlflow.log_params(params)

    def log_metric(self, key, value, step=None):
        mlflow.log_metric(key, float(value), step=step)

    def log_metrics(self, metrics, step=None):
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()}, step=step)

    def log_artifact(self, path):
        mlflow.log_artifact(str(path))

    def set_tag(self, key, value):
        mlflow.set_tag(key, value)

    def end(self, status="FINISHED"):
        mlflow.end_run(status=status)
