import hydra
from omegaconf import DictConfig, OmegaConf
from .optimizers import AdamW
from .losses import CrossEntropyLoss
from uwulm.model.nanogpt import NanoGPT

@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    print("=== UWULM TRAINER ===")
    print(OmegaConf.to_yaml(cfg, resolve=True))

    model = NanoGPT(
        context_length=8,
        vocab_size=8
    )
    epochs = 0
    loss = 0.0
    optimizer = AdamW(
        params=model.parameters(),
        lr=0.01,
        weight_decay=0.001,
        eps=1e-4
    )
    # loss = CrossEntropyLoss(

    # )

    # dataloader = DataLoader(

    # )
    for epoch in range(epochs):
        # for

        optimizer.step()
        print("Epoch ", epoch)
        print("Loss ", loss)

if __name__ == "__main__":
    main()
    