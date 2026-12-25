"""Frente 3: ligações entre empresas viram a tabela `arestas`, uma foto por mês."""
import numpy as np
import pandas as pd

from . import config
from .contratos import validar
from .frente2_noticias import pregao_publico


def montar(brutos: dict, pregoes: pd.DatetimeIndex) -> pd.DataFrame:
    retornos = brutos["precos"].pivot(index="data", columns="ticker", values="retorno")
    tickers = retornos.columns
    n = len(tickers)
    indice = {t: i for i, t in enumerate(tickers)}

    setor = brutos["setores"].set_index("ticker").loc[tickers, "setor"].to_numpy()
    mesmo_setor = (setor[:, None] == setor[None, :]).astype(float)

    noticias = brutos["noticias"].assign(pos=pregao_publico(brutos["noticias"], pregoes),
                                         emp=brutos["noticias"]["ticker"].map(indice))
    pares = noticias.merge(noticias, on="id")
    pares = pares[pares["emp_x"] < pares["emp_y"]]

    # A FAZER com dado real: setor com data de vigência (hoje é uma foto só).
    a, b = np.triu_indices(n, k=1)
    fotos = []
    for p in range(config.JANELA_CORRELACAO, len(pregoes), 21):
        janela = pares[(pares["pos_x"] <= p) & (pares["pos_x"] > p - config.JANELA_COMENCAO)]
        co_mencao = np.zeros((n, n))
        np.add.at(co_mencao, (janela["emp_x"], janela["emp_y"]), 1)

        vigentes = brutos["conselhos"][brutos["conselhos"]["data"] <= pregoes[p]]
        ocupa = pd.crosstab(vigentes["ticker"], vigentes["conselheiro"]).reindex(tickers, fill_value=0)
        ocupa = ocupa.to_numpy().clip(max=1)
        em_comum = ocupa @ ocupa.T

        correlacao = np.corrcoef(retornos.to_numpy()[p - config.JANELA_CORRELACAO + 1: p + 1].T)
        fotos.append(pd.DataFrame({
            "data": pregoes[p], "ticker_a": tickers[a], "ticker_b": tickers[b],
            "mesmo_setor": mesmo_setor[a, b], "co_mencao": co_mencao[a, b],
            "conselheiro_comum": em_comum[a, b].astype(float), "correlacao": correlacao[a, b]}))
    arestas = pd.concat(fotos, ignore_index=True)

    # Correlação é só atributo: sozinha ela não cria ligação (seção 6 do plano).
    ligadas = arestas[["mesmo_setor", "co_mencao", "conselheiro_comum"]].sum(axis=1) > 0
    return validar("arestas", arestas[ligadas])
