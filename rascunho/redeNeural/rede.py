"""Rede neural densa (MLP) só com numpy, para regressão.

Camadas: entrada -> [Linear -> tanh] x k -> Linear -> saída.
Perda: erro quadrático médio. Otimizador: Adam com mini-batches.
"""
import numpy as np


class Rede:
    def __init__(self, tamanhos, semente=0):
        """tamanhos = [n_entrada, oculto1, ..., n_saida]"""
        rng = np.random.default_rng(semente)
        self.W, self.b = [], []
        for n_in, n_out in zip(tamanhos[:-1], tamanhos[1:]):
            # Inicialização Xavier, que combina bem com tanh
            self.W.append(rng.normal(0, np.sqrt(1 / n_in), (n_in, n_out)))
            self.b.append(np.zeros(n_out))
        self.rng = rng

    # ---------- forward ----------
    def forward(self, X):
        """Devolve a saída e guarda as ativações para o backprop."""
        self.ativ = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = z if i == len(self.W) - 1 else np.tanh(z)  # última camada é linear
            self.ativ.append(h)
        return h

    # ---------- backward ----------
    def backward(self, y):
        """Gradientes do MSE em relação a cada W e b (usa o último forward)."""
        n = len(y)
        delta = 2 * (self.ativ[-1] - y) / n           # dPerda/dSaída
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = self.ativ[i].T @ delta
            gb[i] = delta.sum(0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (1 - self.ativ[i] ** 2)  # derivada da tanh
        return gW, gb

    # ---------- treino ----------
    def treinar(self, X, y, epocas=200, lote=64, lr=1e-3, l2=1e-4,
                X_val=None, y_val=None, verbose=20):
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0

        for ep in range(1, epocas + 1):
            ordem = self.rng.permutation(len(X))
            for ini in range(0, len(X), lote):
                idx = ordem[ini:ini + lote]
                self.forward(X[idx])
                gW, gb = self.backward(y[idx])
                gW = [g + l2 * W for g, W in zip(gW, self.W)]  # weight decay (L2)
                grads = gW + gb

                t += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    m[k] = b1 * m[k] + (1 - b1) * g
                    v[k] = b2 * v[k] + (1 - b2) * g ** 2
                    m_hat = m[k] / (1 - b1 ** t)
                    v_hat = v[k] / (1 - b2 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + eps)   # atualiza in-place

            if verbose and ep % verbose == 0:
                msg = f"época {ep:4d}  treino {self.perda(X, y):.4f}"
                if X_val is not None:
                    msg += f"  validação {self.perda(X_val, y_val):.4f}"
                print(msg)
        return self

    def prever(self, X):
        return self.forward(X)

    def perda(self, X, y):
        return float(np.mean((self.forward(X) - y) ** 2))


def checar_gradiente(rede, X, y, h=1e-5):
    """Compara o backprop com a diferença finita num peso qualquer."""
    rede.forward(X)
    gW, _ = rede.backward(y)
    W = rede.W[0]
    i, j = 0, 0
    W[i, j] += h; mais = rede.perda(X, y)
    W[i, j] -= 2 * h; menos = rede.perda(X, y)
    W[i, j] += h
    numerico = (mais - menos) / (2 * h)
    print(f"backprop {gW[0][i, j]:.6f}  numérico {numerico:.6f}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Dados sintéticos: alvo não-linear + ruído
    n, f = 5000, 8
    X = rng.normal(size=(n, f))
    y = (np.sin(X[:, 0]) + X[:, 1] * X[:, 2] - 0.5 * X[:, 3] ** 2
         + 0.1 * rng.normal(size=n))[:, None]

    # Divisão temporal (sem embaralhar), como num backtest
    corte = int(0.8 * n)
    X_tr, X_te, y_tr, y_te = X[:corte], X[corte:], y[:corte], y[corte:]

    # Padroniza usando só o treino
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-9
    X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd
    esc = y_tr.std()
    y_tr_n, y_te_n = y_tr / esc, y_te / esc

    rede = Rede([f, 32, 16, 1])
    checar_gradiente(rede, X_tr[:50], y_tr_n[:50])
    rede.treinar(X_tr, y_tr_n, epocas=100, lr=3e-3, X_val=X_te, y_val=y_te_n)

    prev = rede.prever(X_te) * esc
    mse_rede = np.mean((prev - y_te) ** 2)
    mse_zero = np.mean((y_tr.mean() - y_te) ** 2)
    A = np.c_[X_tr, np.ones(len(X_tr))]
    coef = np.linalg.lstsq(A, y_tr, rcond=None)[0]
    mse_lin = np.mean((np.c_[X_te, np.ones(len(X_te))] @ coef - y_te) ** 2)
    print(f"\nMSE teste  constante {mse_zero:.4f} | linear {mse_lin:.4f} | rede {mse_rede:.4f}")