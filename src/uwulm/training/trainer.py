import hydra
from omegaconf import DictConfig, OmegaConf
from .optimizers import AdamW
from .losses import CrossEntropyLoss
from src.uwulm.model.nanogpt import NanoGPT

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


    model = NanoGPT()
    optimizer = AdamW(
        params=model.extract_params,
        lr=0.1,
        weight_decay=0.01,
        eps=1e-4
    )

    loss_fn = CrossEntropyLoss()
    epochs = 100
    for _ in range(epochs):
        model.train()

        epoch_loss = 0.0
        batch_num = 0

        logits = model(b)
        loss = LossValue(loss_fn, )

        loss.backward()
        optimizer.step()



if __name__ == "__main__":
    main()
