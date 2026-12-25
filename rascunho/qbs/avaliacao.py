"""Teste fora da amostra e ablação: o que cada fonte soma."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config, modelos

FONTES = ["insider", "noticia"]


def blocos_no_tempo(n):
    """Treina no passado e testa no bloco seguinte, sempre andando para a frente.

    Com PASSO >= HORIZONTE, o alvo da última data de treino termina antes ou no dia
    da primeira data de teste, então não há sobreposição.
    """
    assert config.PASSO >= config.HORIZONTE
    limites = np.linspace(int(n * config.INICIO_TESTE), n, config.N_BLOCOS + 1).astype(int)
    for ini, fim in zip(limites[:-1], limites[1:]):
        yield np.arange(ini), np.arange(ini, fim)


def medir(prev, real):
    """ic: correlação de ordem entre previsto e realizado, média das datas.
    acerto: fração das vezes em que acertou se a ação ganha ou perde do índice.
    r2: melhora do erro quadrático contra prever 'retorno igual ao índice'."""
    if np.allclose(prev, prev[:, :1]):
        ics = np.zeros(len(prev))
    else:
        ics = np.array([np.corrcoef(rankdata(p), rankdata(r))[0, 1] if p.std() > 0 else 0.0
                        for p, r in zip(prev, real)])
    return {"ic": ics.mean(), "ic_erro": ics.std(ddof=1) / np.sqrt(len(ics)),
            "acerto": (np.sign(prev) == np.sign(real)).mean(),
            "r2": 1 - ((real - prev) ** 2).sum() / (real ** 2).sum()}


def ablacao(p, com_rede=True) -> pd.DataFrame:
    y = p.alvo[p.datas]
    blocos = list(blocos_no_tempo(len(p.datas)))
    real = np.concatenate([y[te] for _, te in blocos])

    def X(fontes, atraso=0):
        return np.concatenate([p.blocos[f][p.datas - atraso] for f in ["preco", *fontes]], axis=-1)

    linhas = {"ref: repetir último movimento":
              medir(np.concatenate([p.ultimo_mov[p.datas][te] for _, te in blocos]), real)}
    casos = {"linear: só preço": [], "linear: insiders": ["insider"],
             "linear: notícias": ["noticia"], "linear: insiders + notícias": FONTES}
    for nome, fontes in casos.items():
        linhas[nome] = medir(np.concatenate(
            [modelos.linear(X(fontes), y, tr, te) for tr, te in blocos]), real)

    if com_rede and modelos.torch is not None:
        def testar_rede(fontes, vizinhos):
            Xa = np.stack([X(fontes, a) for a in config.ATRASOS], axis=1)
            return medir(np.concatenate(
                [modelos.rede(Xa, p.arestas, y, tr, te, vizinhos) for tr, te in blocos]), real)
        linhas["rede: sem vizinhos (controle)"] = testar_rede(FONTES, "nenhum")
        linhas["rede: grafo embaralhado (controle)"] = testar_rede(FONTES, "embaralhados")
        linhas["rede: grafo real"] = testar_rede(FONTES, "reais")
        linhas["rede: grafo real, sem insiders"] = testar_rede(["noticia"], "reais")
        linhas["rede: grafo real, sem notícias"] = testar_rede(["insider"], "reais")
    return pd.DataFrame(linhas).T
