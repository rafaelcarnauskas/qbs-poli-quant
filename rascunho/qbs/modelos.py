"""Modelos com a mesma interface: recebem treino, devolvem previsão [data, empresa]."""
import numpy as np
from sklearn.linear_model import Ridge

from . import config

try:
    import torch
    from torch import nn
except ImportError:
    torch = None


def _padronizar(X, treino):
    media, desvio = X[treino].mean(axis=(0, 1)), X[treino].std(axis=(0, 1)) + 1e-9
    return (X - media) / desvio


def linear(X, y, treino, teste):
    """Camadas 1 e 2: regressão ridge."""
    X = _padronizar(X, treino)
    F = X.shape[-1]
    m = Ridge(alpha=100.0).fit(X[treino].reshape(-1, F), y[treino].reshape(-1))
    return m.predict(X[teste].reshape(-1, F)).reshape(len(teste), -1)


if torch is not None:
    class Gat(nn.Module):
        """Uma camada de atenção sobre pares (vizinho, atraso), com atributos de aresta.

        X_atrasos: [data, atraso, empresa, feature]; A: [data, empresa, empresa, tipo].
        O peso de cada vizinho depende dele, da empresa, do tipo de ligação e do atraso.
        """

        def __init__(self, n_feat, n_tipos, n_atrasos, oculto=16):
            super().__init__()
            self.proprio = nn.Linear(n_feat, oculto)
            self.mensagem = nn.Linear(n_feat, oculto)
            self.nota_i = nn.Linear(oculto, 1)
            self.nota_j = nn.Linear(oculto, 1)
            self.nota_aresta = nn.Linear(n_tipos, n_atrasos)   # peso por tipo E por atraso
            self.saida = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * oculto, 1))

        def forward(self, X_atrasos, A, mascara):
            D, L, N, _ = X_atrasos.shape
            h = torch.tanh(self.proprio(X_atrasos[:, 0]))              # [D, N, h]
            m = torch.tanh(self.mensagem(X_atrasos))                   # [D, L, N, h]
            nota = (self.nota_i(h)[:, :, None, :]                      # [D, N, N, L]
                    + self.nota_j(m).squeeze(-1).permute(0, 2, 1)[:, None]
                    + self.nota_aresta(A))
            nota = nn.functional.leaky_relu(nota, 0.2)
            nota = nota.masked_fill(~mascara[..., None], -1e9).reshape(D, N, N * L)
            peso = torch.softmax(nota, dim=-1) * mascara.any(-1, keepdim=True)
            m = m.permute(0, 2, 1, 3).reshape(D, N * L, -1)
            return self.saida(torch.cat([h, torch.bmm(peso, m)], dim=-1)).squeeze(-1)


def rede(X_atrasos, A, y, treino, teste, vizinhos="reais", epocas=60):
    """Camada 3. `vizinhos` escolhe o grafo:

    reais          o grafo montado pela Frente 3
    embaralhados   mesmas ligações, mas entre empresas trocadas (controle)
    nenhum         a mesma rede sem ver vizinho algum (controle)
    """
    if vizinhos == "embaralhados":
        troca = np.random.default_rng(0).permutation(A.shape[1])
        A = A[:, troca][:, :, troca]
    liga = A[..., :3].sum(-1) > 0
    if vizinhos == "nenhum":
        liga = np.zeros_like(liga)

    F = X_atrasos.shape[-1]
    base = X_atrasos[treino][:, 0].reshape(-1, F)
    X = torch.tensor((X_atrasos - base.mean(0)) / (base.std(0) + 1e-9), dtype=torch.float32)
    A, liga = torch.tensor(A, dtype=torch.float32), torch.tensor(liga)
    escala = y[treino].std()
    alvo = torch.tensor(y[treino] / escala, dtype=torch.float32)

    soma = 0
    for semente in config.SEMENTES:
        torch.manual_seed(semente)
        m = Gat(F, A.shape[-1], X.shape[1])
        otim = torch.optim.AdamW(m.parameters(), lr=0.02, weight_decay=0.05)
        for _ in range(epocas):
            otim.zero_grad()
            nn.functional.mse_loss(m(X[treino], A[treino], liga[treino]), alvo).backward()
            otim.step()
        m.eval()
        with torch.no_grad():
            soma = soma + m(X[teste], A[teste], liga[teste]).numpy()
    return soma / len(config.SEMENTES) * escala
