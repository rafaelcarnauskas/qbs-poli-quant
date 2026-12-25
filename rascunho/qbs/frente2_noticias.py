"""Frente 2: notícias viram a tabela `eventos_noticias`.

Neste rascunho o vetor da notícia é TF-IDF, só para o fluxo rodar sem baixar modelo.
Na versão real, `vetorizar` vira um modelo de embeddings em português.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .contratos import validar


def pregao_publico(noticias: pd.DataFrame, pregoes: pd.DatetimeIndex) -> np.ndarray:
    """Posição do primeiro pregão em cujo fechamento a notícia já era conhecida."""
    dia = noticias["publicado_em"].dt.normalize()
    tarde = noticias["publicado_em"].dt.hour >= config.HORA_CORTE
    return pregoes.searchsorted(dia + pd.to_timedelta(tarde.astype(int), unit="D"))


def montar(noticias: pd.DataFrame, pregoes: pd.DatetimeIndex, fim_treino: pd.Timestamp):
    t = noticias.copy()
    pos = pregao_publico(t, pregoes)
    t, pos = t[pos < len(pregoes)], pos[pos < len(pregoes)]
    t["data"] = pregoes[pos]

    # Vocabulário e clusters nascem só do treino; notícia nova cai no centro mais próximo.
    unicas = t.drop_duplicates("id")
    treino = unicas.loc[unicas["data"] < fim_treino, "texto"]
    vetorizador = TfidfVectorizer().fit(treino)
    grupos = KMeans(config.N_CLUSTERS, n_init=10, random_state=0).fit(vetorizador.transform(treino))

    distancias = grupos.transform(vetorizador.transform(t["texto"]))
    t["cluster_id"] = distancias.argmin(axis=1)
    t["dist_centroide"] = distancias.min(axis=1)
    return validar("eventos_noticias", t)


def exemplos_por_cluster(noticias, eventos_com_texto, n=5):
    """A FAZER: amostra de notícias por grupo, para o time ler e dar nome."""
    raise NotImplementedError
