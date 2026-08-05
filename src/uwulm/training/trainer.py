import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    print("=== UWULM ===")
    print(OmegaConf.to_yaml(cfg, resolve=True))

    print(f"d_model: {cfg.model.d_model}")
    print(f"n_layers: {cfg.model.n_layers}")
    print(f"max_steps: {cfg.training.max_steps}")


if __name__ == "__main__":
    main()
