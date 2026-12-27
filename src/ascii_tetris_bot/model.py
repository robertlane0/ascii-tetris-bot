"""Small numpy neural network and policy helpers (no deep-learning framework)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import FEATURE_DIM


class MLP:
    """Fully connected neural network with tanh hidden layers and linear output."""

    def __init__(
        self,
        sizes: tuple[int, ...] | list[int],
        seed: int = 0,
        init_scale: float = 1.0,
    ) -> None:
        self.sizes = tuple(int(s) for s in sizes)
        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for i in range(len(self.sizes) - 1):
            n_in, n_out = self.sizes[i], self.sizes[i + 1]
            limit = init_scale * np.sqrt(2.0 / (n_in + n_out))
            self.weights.append(rng.normal(0.0, limit, (n_in, n_out)).astype(np.float32))
            self.biases.append(np.zeros(n_out, dtype=np.float32))
        self._x: np.ndarray | None = None
        self._activations: list[np.ndarray] = []

    @property
    def param_count(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))

    def forward(self, x: np.ndarray, store_cache: bool = True) -> np.ndarray:
        """Forward pass; returns (batch,) for one output or (batch, out_dim)."""
        h = np.asarray(x, dtype=np.float32)
        if h.ndim == 1:
            h = h[None, :]
            single = True
        else:
            single = False
        activations: list[np.ndarray] = [h]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ w + b
            if i < len(self.weights) - 1:
                h = np.tanh(z)
                activations.append(h)
            else:
                h = z
        if store_cache:
            self._x = activations[0]
            self._activations = activations
        if h.shape[1] == 1:
            return h[:, 0] if single else h[:, 0]
        return h

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x, store_cache=False)

    def backward(self, grad_out: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Backpropagate dL/dout from the last forward(store_cache=True) call."""
        if self._x is None:
            raise RuntimeError("forward(store_cache=True) must be called before backward")
        g = np.asarray(grad_out, dtype=np.float32)
        if g.ndim == 1:
            g = g[:, None]
        grads_w: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        grads_b: list[np.ndarray] = [np.empty(0)] * len(self.biases)
        dz = g
        for layer in range(len(self.weights) - 1, -1, -1):
            inp = self._activations[layer]
            grads_w[layer] = inp.T @ dz
            grads_b[layer] = dz.sum(axis=0)
            if layer > 0:
                da = dz @ self.weights[layer].T
                act = self._activations[layer]
                dz = da * (1.0 - act * act)
        return grads_w, grads_b

    def flat_params(self) -> np.ndarray:
        parts: list[np.ndarray] = []
        for w, b in zip(self.weights, self.biases):
            parts.append(w.ravel())
            parts.append(b.ravel())
        return np.concatenate(parts).astype(np.float32)

    def set_flat_params(self, theta: np.ndarray) -> None:
        idx = 0
        for w, b in zip(self.weights, self.biases):
            n = w.size
            w[...] = theta[idx : idx + n].reshape(w.shape)
            idx += n
            n = b.size
            b[...] = theta[idx : idx + n].reshape(b.shape)
            idx += n

    def copy_from(self, other: "MLP") -> None:
        for w, ow in zip(self.weights, other.weights):
            w[...] = ow
        for b, ob in zip(self.biases, other.biases):
            b[...] = ob

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        payload: dict[str, np.ndarray] = {}
        for i, w in enumerate(self.weights):
            payload[f"W{i}"] = w
        for i, b in enumerate(self.biases):
            payload[f"b{i}"] = b
        payload["sizes"] = np.array(self.sizes, dtype=np.int64)
        if metadata:
            for k, v in metadata.items():
                payload[f"meta_{k}"] = np.array(v)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "MLP":
        data = np.load(path, allow_pickle=False)
        sizes = tuple(int(s) for s in data["sizes"])
        net = cls(sizes)
        for i in range(len(net.weights)):
            net.weights[i][...] = data[f"W{i}"].astype(np.float32)
            net.biases[i][...] = data[f"b{i}"].astype(np.float32)
        return net


class Adam:
    """Adam optimizer operating on an MLP's weights and biases."""

    def __init__(
        self,
        net: MLP,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.net = net
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m_w = [np.zeros_like(w) for w in net.weights]
        self.v_w = [np.zeros_like(w) for w in net.weights]
        self.m_b = [np.zeros_like(b) for b in net.biases]
        self.v_b = [np.zeros_like(b) for b in net.biases]

    def step(
        self,
        grads_w: list[np.ndarray],
        grads_b: list[np.ndarray],
        lr: float | None = None,
    ) -> None:
        self.t += 1
        lr = self.lr if lr is None else lr
        b1, b2 = self.beta1, self.beta2
        c1 = 1.0 - b1**self.t
        c2 = 1.0 - b2**self.t
        for i, (w, g) in enumerate(zip(self.net.weights, grads_w)):
            self.m_w[i] = b1 * self.m_w[i] + (1 - b1) * g
            self.v_w[i] = b2 * self.v_w[i] + (1 - b2) * (g * g)
            mh = self.m_w[i] / c1
            vh = self.v_w[i] / c2
            w -= (lr * mh / (np.sqrt(vh) + self.eps)).astype(np.float32)
        for i, (b, g) in enumerate(zip(self.net.biases, grads_b)):
            self.m_b[i] = b1 * self.m_b[i] + (1 - b1) * g
            self.v_b[i] = b2 * self.v_b[i] + (1 - b2) * (g * g)
            mh = self.m_b[i] / c1
            vh = self.v_b[i] / c2
            b -= (lr * mh / (np.sqrt(vh) + self.eps)).astype(np.float32)


class PlacementPolicy:
    """Neural placement evaluator: maps placement features to a scalar score."""

    def __init__(
        self,
        hidden: int = 24,
        seed: int = 0,
        sizes: tuple[int, ...] | None = None,
    ) -> None:
        if sizes is None:
            sizes = (FEATURE_DIM, hidden, 1)
        self.sizes = tuple(int(s) for s in sizes)
        self.net = MLP(self.sizes, seed=seed)

    def scores(self, features: np.ndarray) -> np.ndarray:
        return self.net.predict(features).reshape(-1)

    def choose(
        self,
        features: np.ndarray,
        rng: np.random.Generator | None = None,
        epsilon: float = 0.0,
    ) -> int:
        if epsilon > 0.0 and rng is not None and rng.random() < epsilon:
            return int(rng.integers(features.shape[0]))
        return int(np.argmax(self.scores(features)))

    def save(self, path: str | Path, **metadata) -> None:
        self.net.save(path, metadata=metadata)

    @classmethod
    def load(cls, path: str | Path) -> "PlacementPolicy":
        net = MLP.load(path)
        pol = cls(sizes=net.sizes)
        pol.net = net
        return pol
