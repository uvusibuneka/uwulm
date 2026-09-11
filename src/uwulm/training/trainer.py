import hydra
from omegaconf import DictConfig, OmegaConf

from .optimizers import SGD
from .autograd import CrossEntropyLoss

from ..model.lab1 import Mushrooms
from ..data.dataset import MushroomLoader, MushroomsDataset
from ..data.onehot_encoding import OneHotEncoding

@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    print("=== UWULM TRAINER ===")
    print(OmegaConf.to_yaml(cfg, resolve=True))

    batch_size = 32
    epochs = 200

    dataset = MushroomsDataset()

    dataloader = MushroomLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    dataset = OneHotEncoding()(dataset, features=dataset.columns)

    model = Mushrooms(d_model=32, in_features=len(dataset))

    # optimizer = AdamW(
    #     params=model.parameters(),
    #     lr=0.01,
    #     weight_decay=0.001,
    #     eps=1e-4,
    # )

    # optimizer = SGD(
    #     params=model.paramaters(),
    #     lr=0.001
    # )
    # loss_fn = CrossEntropyLoss()

    # for epoch in range(epochs):
    #     epoch_loss = 0.0

    #     for x, targets in dataloader:
    #         optimizer.zero_grad()

    #         logits = model.forward(x)

    #         loss = loss_fn.forward(
    #             logits=logits,
    #             target=targets,
    #         )

    #         loss.backward()

    #         optimizer.step()

    #         epoch_loss += float(loss.data)

    #     print("Epoch", epoch)
    #     print("Loss", epoch_loss / len(dataloader))


if __name__ == "__main__":
    main()
    