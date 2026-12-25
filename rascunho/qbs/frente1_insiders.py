"""Frente 1: negociações de insiders viram a tabela `sinais_insider`."""
import numpy as np
import pandas as pd

from . import config
from .contratos import validar

MOTIVOS_DE_ROTINA = {"Plano de remuneração"}   # a lista real sai do dicionário da CVM


def montar(negocios: pd.DataFrame, pregoes: pd.DatetimeIndex) -> pd.DataFrame:
    t = negocios[~negocios["motivo"].isin(MOTIVOS_DE_ROTINA)].copy()

    # Vale a data de ENTREGA. Usar a data do negócio seria ver o futuro.
    pos = pregoes.searchsorted(t["data_entrega"])
    t, pos = t[pos < len(pregoes)], pos[pos < len(pregoes)]
    t["data"] = pregoes[pos]
    t = t.sort_values(["data", "data_negocio"]).reset_index(drop=True)

    # Tamanho da operação contra o passado do mesmo órgão na mesma empresa.
    t["log_volume"] = np.log(t["volume"])
    passado = t.groupby(["ticker", "orgao"])["log_volume"]
    media = passado.transform(lambda s: s.shift().expanding(3).mean())
    desvio = passado.transform(lambda s: s.shift().expanding(3).std())
    t["z_historico"] = ((t["log_volume"] - media) / desvio).clip(-3, 3).fillna(0.0)

    # Quantos órgãos diferentes agiram no mesmo sentido nos últimos 30 dias.
    t["n_orgaos_janela"] = [
        t.loc[(t["ticker"] == r.ticker) & (t["tipo"] == r.tipo) & (t["data"] <= r.data)
              & (t["data"] > r.data - pd.Timedelta(days=30)), "orgao"].nunique()
        for r in t.itertuples()
    ]
    return validar("sinais_insider", t)
