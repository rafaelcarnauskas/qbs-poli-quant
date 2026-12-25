"""Liga as frentes: dados brutos entram, painel sai."""
import pandas as pd

from . import config, frente1_insiders, frente2_noticias, frente3_grafo, painel
from .contratos import validar


def montar_painel(brutos: dict) -> painel.Painel:
    precos = validar("precos", brutos["precos"])
    pregoes = pd.DatetimeIndex(sorted(precos["data"].unique()))
    # Clusters param de aprender antes da primeira data de teste.
    inicio = config.JANELA_CORRELACAO + max(config.ATRASOS)
    fim_treino = pregoes[inicio + int((len(pregoes) - config.HORIZONTE - inicio)
                                      * config.INICIO_TESTE) - config.PASSO]
    return painel.montar(
        precos,
        frente1_insiders.montar(brutos["negocios"], pregoes),
        frente2_noticias.montar(brutos["noticias"], pregoes, fim_treino),
        frente3_grafo.montar(brutos, pregoes),
    )
