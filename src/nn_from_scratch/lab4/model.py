import numpy as np

from ..core.autograd import Tensor
from ..core.backend import get_array_module
from ..core.layers import Linear, Module


LATENT_DIM = 64
BETA = 0.25
ADV_WEIGHT = 3.0


def sigmoid(x):
    return (x * Tensor(0.5)).tanh() * Tensor(0.5) + Tensor(0.5)


def bce_logits(logits, target):
    xp = get_array_module()
    shift = Tensor(xp.maximum(0, logits.data))
    return shift + ((-shift).exp() + (logits - shift).exp()).log() - logits * target


class Encoder(Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc1 = Linear(784, 512)
        self.fc2 = Linear(512, 256)
        self.mu = Linear(256, latent_dim)
        self.logvar = Linear(256, latent_dim)

    def forward(self, x):
        h = self.fc2(self.fc1(x).tanh()).tanh()
        return self.mu(h), self.logvar(h)


class Generator(Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc1 = Linear(latent_dim, 256)
        self.fc2 = Linear(256, 512)
        self.fc3 = Linear(512, 784)

    def forward(self, z):
        return self.fc3(self.fc2(self.fc1(z).tanh()).tanh())


class Discriminator(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(784, 256)
        self.fc2 = Linear(256, 128)
        self.fc3 = Linear(128, 1)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x).tanh()).tanh())


class GANVAE(Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.generator = Generator(latent_dim)
        self.discriminator = Discriminator()

    def forward(self, x, sample=True):
        xp = get_array_module()
        mu, logvar = self.encoder(x)
        z = mu

        if sample:
            eps = Tensor(xp.random.standard_normal(mu.data.shape).astype(xp.float32))
            z = mu + (logvar * Tensor(0.5)).exp() * eps

        return self.generator(z), mu, logvar


class DigitClassifier(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(784, 256)
        self.fc2 = Linear(256, 128)
        self.fc3 = Linear(128, 10)

    def forward(self, x):
        return self.fc3(self.fc2(self.fc1(x).tanh()).tanh())


def float32(model):
    xp = get_array_module()
    for p in model.parameters():
        p.data = p.data.astype(xp.float32)
    return model


def train_step(model, clean, noisy, opt_d, opt_vae):
    xp = get_array_module()
    real = Tensor(clean)
    reconstructed, mu, logvar = model(Tensor(noisy))
    prior = model.generator(
        Tensor(xp.random.standard_normal((len(clean), LATENT_DIM)).astype(xp.float32))
    )
    restored, generated = sigmoid(reconstructed), sigmoid(prior)
    d = model.discriminator
    opt_d.zero_grad()
    real_loss = bce_logits(d(real), Tensor(1.0)).mean()
    fake_loss = (
        bce_logits(d(Tensor(restored.data)), Tensor(0.0)).mean()
        + bce_logits(d(Tensor(generated.data)), Tensor(0.0)).mean()
    ) * Tensor(0.5)
    d_loss = (real_loss + fake_loss) * Tensor(0.5)

    d_loss.backward()
    opt_d.step()

    opt_vae.zero_grad()
    opt_d.zero_grad()
    recon_loss = bce_logits(reconstructed, real).sum(axis=1).mean()
    kl_loss = (mu * mu + logvar.exp() - logvar - Tensor(1.0)).sum(axis=1).mean() * Tensor(0.5)
    adv_loss = (
        bce_logits(d(restored), Tensor(1.0)).mean() + bce_logits(d(generated), Tensor(1.0)).mean()
    ) * Tensor(0.5)
    total = recon_loss + Tensor(BETA) * kl_loss + Tensor(ADV_WEIGHT) * adv_loss

    total.backward()
    opt_vae.step()
    return np.array([float(v.data) for v in (total, recon_loss, kl_loss, adv_loss, d_loss)])
