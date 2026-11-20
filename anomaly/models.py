import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch import nn

MIN_ERROR_SCALE = 0.05


class IsolationForestDetector:
    name = "isolation_forest"

    def __init__(self, seed: int = 42, n_estimators: int = 300):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.model.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)


class Autoencoder(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...] = (32, 16), latent: int = 4):
        super().__init__()
        dims = [n_features, *hidden, latent]
        self.encoder = self._stack(dims)
        self.decoder = self._stack(dims[::-1], last_activation=False)

    @staticmethod
    def _stack(dims: list[int], last_activation: bool = True) -> nn.Sequential:
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Linear(a, b))
            if last_activation or i < len(dims) - 2:
                layers.append(nn.GELU())
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    name = "autoencoder"

    def __init__(self, n_features: int, n_models: int = 5, epochs: int = 60, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
        self.n_features = n_features
        self.n_models = n_models
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.models: list[Autoencoder] = []
        self.scales: list[np.ndarray] = []
        self.history: list[tuple[float, float]] = []

    def fit(self, X: np.ndarray, val_fraction: float = 0.1, patience: int = 8) -> "AutoencoderDetector":
        for k in range(self.n_models):
            model, scale, history = self._fit_one(X, self.seed + k, val_fraction, patience)
            self.models.append(model)
            self.scales.append(scale)
            if k == 0:
                self.history = history
        return self

    def _fit_one(self, X: np.ndarray, seed: int, val_fraction: float, patience: int) -> tuple[Autoencoder, np.ndarray, list[tuple[float, float]]]:
        torch.manual_seed(seed)
        idx = np.random.default_rng(seed).permutation(len(X))
        n_val = int(len(X) * val_fraction)
        X_val = torch.from_numpy(X[idx[:n_val]])
        X_train = torch.from_numpy(X[idx[n_val:]])
        model = Autoencoder(self.n_features)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
        loss_fn = nn.MSELoss()
        history: list[tuple[float, float]] = []
        best, best_state, stale = float("inf"), None, 0
        for _ in range(self.epochs):
            model.train()
            perm = torch.randperm(len(X_train))
            total = 0.0
            for start in range(0, len(X_train), self.batch_size):
                batch = X_train[perm[start:start + self.batch_size]]
                optimizer.zero_grad()
                loss = loss_fn(model(batch), batch)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            val_loss = float(_errors(model, X_val).mean())
            scheduler.step(val_loss)
            history.append((total / len(X_train), val_loss))
            if val_loss < best - 1e-5:
                best, stale = val_loss, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        model.load_state_dict(best_state)
        scale = np.maximum(_errors(model, X_val).mean(axis=0), MIN_ERROR_SCALE)
        return model, scale, history

    def feature_errors(self, X: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(X)
        return np.mean([_errors(m, x) / s for m, s in zip(self.models, self.scales)], axis=0)

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.feature_errors(X).mean(axis=1)


@torch.no_grad()
def _errors(model: Autoencoder, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return ((model(x) - x) ** 2).numpy()
