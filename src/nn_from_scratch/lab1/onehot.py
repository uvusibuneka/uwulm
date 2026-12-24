from .data import MushroomDataset


class Transform:
    def __call__(self, dataset: MushroomDataset, features: list[str]) -> MushroomDataset:
        raise NotImplementedError


class OneHotEncoding(Transform):
    def __call__(self, dataset: MushroomDataset, features: list[str]) -> MushroomDataset:
        for f in features:
            cats = dataset[f].unique()
            cats = cats[:-1]
            for c in cats:
                dataset.data[f"{f}_{c}"] = dataset.data[f] == c
            dataset.data.drop(f, axis=1, inplace=True)

        return dataset
