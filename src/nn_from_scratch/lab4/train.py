import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, f1_score

from ..core.autograd import CrossEntropyLoss, Tensor
from ..core.backend import backend_name, get_array_module, set_array_backend, to_numpy
from ..core.optimizers import Adam
from .data import load_mnist
from .model import GANVAE, DigitClassifier, bce_logits, float32, sigmoid


LATENT_DIM = 64
NOISE_STD = 0.2
BETA = 0.25
ADV_WEIGHT = 3.0


def corrupt(x, rng):
    return np.clip(x + rng.normal(0, NOISE_STD, x.shape).astype(np.float32), 0, 1)


def batches(x, batch_size):
    for i in range(0, len(x), batch_size):
        yield x[i:i + batch_size]


def save_weights(model, path):
    np.savez(path, **{f'param_{i}': to_numpy(p.data) for i, p in enumerate(model.parameters())})


def classify(classifier, images, batch_size):
    predictions = [to_numpy(classifier(Tensor(x)).data).argmax(axis=1)
                   for x in batches(images, batch_size)]
    return np.concatenate(predictions)


def train_classifier(classifier, train_x, train_y, val_x, val_y, args, rng):
    optimizer = Adam(0.001, classifier.parameters())
    criterion = CrossEntropyLoss()
    for epoch in range(1, args.classifier_epochs + 1):
        total = 0.0
        for indices in batches(rng.permutation(len(train_x)), args.batch_size):
            optimizer.zero_grad()
            loss = criterion(classifier(Tensor(train_x[indices])), train_y[indices])
            loss.backward()
            optimizer.step()
            total += float(loss.data) * len(indices)
        f1 = f1_score(val_y, classify(classifier, val_x, args.batch_size), average='macro')
        metrics = {'classifier_loss': total / len(train_x), 'classifier_val_f1': f1}
        mlflow.log_metrics(metrics, step=epoch)
        logging.info(f'classifier epoch {epoch}: {metrics}')


def train_batch(model, clean, noisy, opt_d, opt_vae):
    xp = get_array_module()
    real = Tensor(clean)
    reconstructed, mu, logvar = model(Tensor(noisy))
    prior = model.generator(Tensor(xp.random.standard_normal((len(clean), LATENT_DIM)).astype(xp.float32)))
    restored, generated = sigmoid(reconstructed), sigmoid(prior)
    d = model.discriminator
    opt_d.zero_grad()
    real_loss = bce_logits(d(real), Tensor(1.0)).mean()
    fake_loss = (bce_logits(d(Tensor(restored.data)), Tensor(0.0)).mean()
                 + bce_logits(d(Tensor(generated.data)), Tensor(0.0)).mean()) * Tensor(0.5)
    d_loss = (real_loss + fake_loss) * Tensor(0.5)
    d_loss.backward()
    opt_d.step()

    opt_vae.zero_grad()
    opt_d.zero_grad()
    recon_loss = bce_logits(reconstructed, real).sum(axis=1).mean()
    kl_loss = (mu * mu + logvar.exp() - logvar - Tensor(1.0)).sum(axis=1).mean() * Tensor(0.5)
    adv_loss = (bce_logits(d(restored), Tensor(1.0)).mean()
                + bce_logits(d(generated), Tensor(1.0)).mean()) * Tensor(0.5)
    total = recon_loss + Tensor(BETA) * kl_loss + Tensor(ADV_WEIGHT) * adv_loss
    total.backward()
    opt_vae.step()
    return np.array([float(v.data) for v in (total, recon_loss, kl_loss, adv_loss, d_loss)])


def reconstruct(model, x, batch_size):
    result, latents = [], []
    for batch in batches(x, batch_size):
        logits, mu, _ = model(Tensor(batch), sample=False)
        result.append(to_numpy(sigmoid(logits).data))
        latents.append(to_numpy(mu.data))
    return np.concatenate(result), np.concatenate(latents)


def save_grid(images, path):
    fig, axes = plt.subplots(len(images) // 8, 8, figsize=(8, len(images) // 8))
    for ax, image in zip(axes.flat, images):
        ax.imshow(image.reshape(28, 28), cmap='gray', vmin=0, vmax=1)
        ax.axis('off')
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def report(y, predictions, prefix, output_dir):
    scores = classification_report(y, predictions, labels=np.arange(10), output_dict=True, zero_division=0)
    result = {f'{prefix}_accuracy': scores['accuracy']}
    for label, metrics in scores.items():
        if label == 'accuracy':
            continue
        for metric, value in metrics.items():
            result[f'{prefix}_{label.replace(" ", "_")}_{metric.replace("-", "_")}'] = value
    mlflow.log_metrics(result)
    with open(output_dir / f'{prefix}_report.json', 'w') as f:
        json.dump(scores, f, indent=2)
    display = ConfusionMatrixDisplay.from_predictions(y, predictions, labels=np.arange(10), cmap='Blues')
    display.figure_.savefig(output_dir / f'{prefix}_confusion.png', dpi=140, bbox_inches='tight')
    plt.close(display.figure_)
    return result


def run(args):
    xp = get_array_module()
    rng = np.random.default_rng(42)
    xp.random.seed(42)
    (train_x, train_y), (test_x, test_y) = load_mnist(args.data_dir)
    order = rng.permutation(len(train_x))
    val_idx, train_idx = order[:5000], order[5000:5000 + args.max_train_samples]
    val_x, val_y = train_x[val_idx], train_y[val_idx]
    train_x, train_y = train_x[train_idx], train_y[train_idx]
    val_noisy = corrupt(val_x, rng)
    test_noisy = corrupt(test_x, rng)
    model = float32(GANVAE(LATENT_DIM))
    classifier = float32(DigitClassifier())
    train_classifier(classifier, train_x, train_y, val_x, val_y, args, rng)
    save_weights(classifier, args.output_dir / 'classifier.npz')
    opt_d = Adam(0.0003, model.discriminator.parameters())
    opt_vae = Adam(0.001, model.encoder.parameters() + model.generator.parameters())
    fixed_z = Tensor(xp.random.standard_normal((64, LATENT_DIM)).astype(xp.float32))
    history = []
    best_f1 = -1
    names = ('loss', 'reconstruction_loss', 'kl_loss', 'adversarial_loss', 'discriminator_loss')

    for epoch in range(1, args.epochs + 1):
        total = np.zeros(len(names))
        for indices in batches(rng.permutation(len(train_x)), args.batch_size):
            clean = train_x[indices]
            total += len(clean) * train_batch(model, clean, corrupt(clean, rng), opt_d, opt_vae)
        restored, _ = reconstruct(model, val_noisy, args.batch_size)
        f1 = f1_score(val_y, classify(classifier, restored, args.batch_size), average='macro')
        mse = float(np.mean((restored - val_x) ** 2))
        metrics = dict(zip(names, total / len(train_x)))
        metrics.update(val_mse=mse, val_f1=f1, val_psnr=-10 * np.log10(mse))
        mlflow.log_metrics(metrics, step=epoch)
        history.append(dict(epoch=epoch, **metrics))
        pd.DataFrame(history).to_csv(args.output_dir / 'history.csv', index=False)
        logging.info(f'epoch {epoch}: {metrics}')
        save_grid(np.concatenate([val_x[:16], val_noisy[:16], restored[:16]]), args.output_dir / f'restoration_{epoch:03d}.png')
        save_grid(to_numpy(sigmoid(model.generator(fixed_z)).data), args.output_dir / f'generated_{epoch:03d}.png')
        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch
            save_weights(model, args.output_dir / 'model.npz')

    mlflow.log_metrics({'best_val_f1': best_f1, 'best_epoch': best_epoch})
    with np.load(args.output_dir / 'model.npz') as weights:
        for i, p in enumerate(model.parameters()):
            p.data[...] = xp.asarray(weights[f'param_{i}'])
    restored, latents = reconstruct(model, test_noisy, args.batch_size)
    mse = float(np.mean((restored - test_x) ** 2))
    mlflow.log_metrics({'test_mse': mse, 'test_psnr': -10 * np.log10(mse), 'noisy_mse': float(np.mean((test_noisy-test_x)**2))})
    for prefix, images in [('clean', test_x), ('noisy', test_noisy), ('restored', restored)]:
        scores = report(test_y, classify(classifier, images, args.batch_size), prefix, args.output_dir)
        logging.info(f'{prefix} test macro F1: {scores[f"{prefix}_macro_avg_f1_score"]:.4f}')
    save_grid(np.concatenate([test_x[:16], test_noisy[:16], restored[:16]]), args.output_dir / 'test_restoration.png')
    fig, ax = plt.subplots(figsize=(8, 5))
    points = PCA(n_components=2).fit_transform(latents)
    ax.scatter(points[:, 0], points[:, 1], c=test_y, cmap='tab10', s=3, alpha=0.6)
    fig.savefig(args.output_dir / 'latent_pca.png', dpi=140)
    plt.close(fig)
    df = pd.DataFrame(history).set_index('epoch')
    axes = df.plot(subplots=True, figsize=(8, 12), legend=False, title=df.columns.tolist())
    axes[0].figure.tight_layout()
    axes[0].figure.savefig(args.output_dir / 'losses.png', dpi=140)
    plt.close(axes[0].figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/lab4_vae_gan'))
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--classifier-epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-train-samples', type=int, default=55000)
    parser.add_argument('--array-backend', default='auto')
    args = parser.parse_args()
    set_array_backend(args.array_backend)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / 'train.log', mode='w')])
    mlflow.set_experiment('lab4-vae-gan')
    with mlflow.start_run():
        mlflow.log_params(dict(vars(args), backend=backend_name(), latent_dim=LATENT_DIM,
                               noise_std=NOISE_STD, beta=BETA, adversarial_weight=ADV_WEIGHT,
                               seed=42, classifier_lr=0.001, vae_lr=0.001, discriminator_lr=0.0003))
        try:
            run(args)
        finally:
            mlflow.log_artifacts(str(args.output_dir))


if __name__ == '__main__':
    main()

