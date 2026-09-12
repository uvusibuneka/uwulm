import hydra
from omegaconf import DictConfig, OmegaConf

from .optimizers import SGD
from .autograd import CrossEntropyLoss

from ..model.lab1 import Mushrooms
from ..data.dataset import MushroomLoader, MushroomsDataset
from ..data.onehot_encoding import OneHotEncoding
from .autograd import Tensor
from sklearn.model_selection import train_test_split
import pandas as pd



@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    print("=== UWULM TRAINER ===")
    print(OmegaConf.to_yaml(cfg, resolve=True))
    columns = [
                "class",
                "cap-shape",
                "cap-surface",
                "cap-color",
                "bruises",
                "odor",
                "gill-attachment",
                "gill-spacing",
                "gill-size",
                "gill-color",
                "stalk-shape",
                "stalk-root",
                "stalk-surface-above-ring",
                "stalk-surface-below-ring",
                "stalk-color-above-ring",
                "stalk-color-below-ring",
                "veil-type",
                "veil-color",
                "ring-number",
                "ring-type",
                "spore-print-color",
                "population",
                "habitat",
            ]
    data = pd.read_csv("./data/raw/agaricus-lepiota.data", header=None, names=columns)
    data["class"] = data["class"].map({
        "e": 0,
        "p": 1,
    })
    X_train, X_test, y_train, y_test = train_test_split(data.drop("class", axis=1), data["class"], random_state=42, test_size=0.1)
    dataset = MushroomsDataset(data=X_train, target=y_train)
    batch_size = 32
    epochs = 50
    columns.remove("class")
    dataset = OneHotEncoding()(dataset, features=columns)
    dataloader = MushroomLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    
    model = Mushrooms(d_model=128, in_features=dataset.data.shape[1])

    # optimizer = AdamW(
    #     params=model.parameters(),
    #     lr=0.01,
    #     weight_decay=0.001,
    #     eps=1e-4,
    # )

    optimizer = SGD(
        params=model.parameters(),
        lr=0.05
    )
    loss_fn = CrossEntropyLoss()

    for epoch in range(epochs):
        epoch_loss = 0.0

        for x, targets in dataloader:
            optimizer.zero_grad()
            logits = model.forward(Tensor(data=x))

            loss = loss_fn.forward(
                logits=logits,
                target=targets,
            )

            loss.backward()

            optimizer.step()

            epoch_loss += float(loss.data)

        print("Epoch", epoch)
        print("Loss", epoch_loss * batch_size / len(dataset))

    logits = model.forward(Tensor(data=X_test))

if __name__ == "__main__":
    main()
    