"""Junta as quatro tabelas em um painel [data, empresa, feature] e no alvo."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


@dataclass
class Painel:
    pregoes: pd.DatetimeIndex
    blocos: dict            # nome da fonte -> array [pregão, empresa, features]
    alvo: np.ndarray        # retorno acumulado menos o do índice, de t+1 a t+HORIZONTE
    ultimo_mov: np.ndarray  # retorno em excesso dos últimos HORIZONTE pregões
    datas: np.ndarray       # posições dos pregões em que há previsão
    arestas: np.ndarray     # [previsão, empresa, empresa, tipo de ligação]


def _soma_movel(x, janela):
    acumulado = np.concatenate([np.zeros((1, *x.shape[1:])), x.cumsum(axis=0)])
    fim = np.arange(1, len(x) + 1)
    return acumulado[fim] - acumulado[np.maximum(fim - janela, 0)]


def montar(precos, insiders, eventos, arestas) -> Painel:
    r = precos.pivot(index="data", columns="ticker", values="retorno")
    pregoes, tickers = r.index, r.columns
    T, N = r.shape
    # Índice provisório: média simples do universo. Na versão real, Ibovespa ou o setor.
    excesso = r.to_numpy() - r.to_numpy().mean(axis=1, keepdims=True)

    def pos(t):
        return pregoes.get_indexer(t["data"]), tickers.get_indexer(t["ticker"])

    ins = np.zeros((T, N, 2))
    lado = np.where(insiders["tipo"] == "Compra", 1.0, -1.0)
    np.add.at(ins[..., 0], pos(insiders), lado * (1 + insiders["z_historico"].clip(-0.9, 3)))
    np.add.at(ins[..., 1], pos(insiders), lado * insiders["n_orgaos_janela"])

    noti = np.zeros((T, N, config.N_CLUSTERS))
    np.add.at(noti, (*pos(eventos), eventos["cluster_id"].to_numpy()), 1.0)

    blocos = {
        "preco": np.stack([_soma_movel(excesso, 5), _soma_movel(excesso, 21)], axis=-1),
        "insider": _soma_movel(ins, config.JANELA_INSIDER),
        "noticia": _soma_movel(noti, config.JANELA_NOTICIA),
    }

    H = config.HORIZONTE
    alvo = np.full((T, N), np.nan)
    alvo[:-H] = _soma_movel(excesso, H)[H:]
    inicio = config.JANELA_CORRELACAO + max(config.ATRASOS)
    datas = np.arange(inicio, T - H, config.PASSO)

    # Em cada previsão vale a última foto do grafo já disponível.
    tipos = ["mesmo_setor", "co_mencao", "conselheiro_comum", "correlacao"]
    fotos = {}
    for d, g in arestas.groupby("data"):
        m = np.zeros((N, N, len(tipos)))
        a, b = tickers.get_indexer(g["ticker_a"]), tickers.get_indexer(g["ticker_b"])
        m[a, b] = m[b, a] = g[tipos].to_numpy()
        fotos[d] = m
    dias = pd.DatetimeIndex(sorted(fotos))
    grafo = np.stack([fotos[dias[dias.searchsorted(pregoes[t], side="right") - 1]] for t in datas])
    grafo[..., 1] = np.log1p(grafo[..., 1])
    return Painel(pregoes, blocos, alvo, _soma_movel(excesso, H), datas, grafo)
