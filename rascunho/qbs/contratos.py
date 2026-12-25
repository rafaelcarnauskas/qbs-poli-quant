"""Formato das quatro tabelas trocadas entre as frentes (seção 7 do plano).

Regra comum: `data` é o pregão em que a informação já era PÚBLICA, nunca a data do fato.

Diferença em relação ao plano: a tabela de insiders usa `n_orgaos_janela` no lugar de
`n_diretores_janela`, e o z-score compara com o histórico do órgão, não da pessoa.
O motivo está no README deste rascunho.
"""
import pandas as pd

CONTRATOS = {
    "precos": ["data", "ticker", "retorno"],
    "sinais_insider": ["data", "ticker", "tipo", "volume", "z_historico", "n_orgaos_janela"],
    "eventos_noticias": ["data", "ticker", "cluster_id", "dist_centroide"],
    "arestas": ["data", "ticker_a", "ticker_b", "mesmo_setor", "co_mencao",
                "conselheiro_comum", "correlacao"],
}


def validar(nome: str, tabela: pd.DataFrame) -> pd.DataFrame:
    """Confere colunas, datas e vazios. Cada frente chama antes de entregar a tabela."""
    colunas = CONTRATOS[nome]
    faltam = set(colunas) - set(tabela.columns)
    if faltam:
        raise ValueError(f"{nome}: faltam as colunas {sorted(faltam)}")
    tabela = tabela[colunas]
    if not pd.api.types.is_datetime64_any_dtype(tabela["data"]):
        raise ValueError(f"{nome}: a coluna data precisa ser datetime")
    if tabela.isna().any().any():
        raise ValueError(f"{nome}: há valores vazios")
    return tabela.sort_values("data").reset_index(drop=True)
