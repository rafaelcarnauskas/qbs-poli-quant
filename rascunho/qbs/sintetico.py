"""Dados FALSOS no formato bruto que cada frente receberia. Nada aqui é resultado.

`sinal` controla o efeito plantado nos retornos:
  sinal=1  existe efeito de insider, de notícia e de contágio entre vizinhos.
           Serve para conferir se o código consegue achar o que sabemos que está lá.
  sinal=0  retornos são puro ruído. Serve para conferir se o código NÃO acha nada;
           se achar, há vazamento de futuro.
"""
import numpy as np
import pandas as pd

TEXTOS = {
    "troca_ceo": "conselho anuncia novo presidente executivo sucessao renuncia diretor cargo",
    "processo": "justica processo judicial multa acao condenacao tribunal investigacao",
    "contrato": "empresa assina contrato fornecimento novo cliente acordo receita parceria",
    "resultado": "lucro trimestre resultado ebitda receita margem balanco divulgado",
    "aquisicao": "aquisicao compra participacao fusao oferta controle negociacao concluida",
    "divida": "emissao debentures divida credito captacao vencimento banco taxa",
}
EFEITO = {"processo": -1.0, "contrato": 1.0}   # os demais tipos não mexem no preço
ORGAOS = ["Conselho de Administração", "Diretoria", "Controlador"]


def gerar(sinal: float = 1.0, n_empresas: int = 40, n_pregoes: int = 1250, semente: int = 7):
    rng = np.random.default_rng(semente)
    datas = pd.bdate_range("2020-01-02", periods=n_pregoes)
    tickers = [f"FAKE{i:02d}" for i in range(n_empresas)]

    setores = pd.DataFrame({"ticker": tickers, "setor": rng.integers(0, 8, n_empresas)})

    # Conselheiros: algumas pessoas sentam em dois conselhos, o que cria as ligações.
    linhas = [(datas[0], t, f"pessoa_{i}_{k}") for i, t in enumerate(tickers) for k in range(4)]
    vizinho = np.zeros((n_empresas, n_empresas))
    for c in range(n_empresas):
        a, b = rng.choice(n_empresas, 2, replace=False)
        linhas += [(datas[0], tickers[a], f"comum_{c}"), (datas[0], tickers[b], f"comum_{c}")]
        vizinho[a, b] = vizinho[b, a] = 1
    conselhos = pd.DataFrame(linhas, columns=["data", "ticker", "conselheiro"])

    desvio = 0.015
    retorno = rng.normal(0, desvio, (n_pregoes, n_empresas))
    retorno += rng.normal(0, 0.01, (n_pregoes, 1))                         # mercado
    retorno += rng.normal(0, 0.006, (n_pregoes, 8))[:, setores["setor"]]   # setor

    # Notícias
    choque = np.zeros((n_pregoes, n_empresas))
    noticias, tipos = [], list(TEXTOS)
    for i in range(int(n_pregoes * n_empresas * 0.06)):
        d, e, tipo = rng.integers(n_pregoes), rng.integers(n_empresas), rng.choice(tipos)
        hora = int(rng.integers(8, 22))
        texto = " ".join(rng.choice(TEXTOS[tipo].split(), 7))
        citadas = [e]
        if rng.random() < 0.15:
            citadas.append(int(rng.integers(n_empresas)))
        for c in set(citadas):
            noticias.append((i, datas[d] + pd.Timedelta(hours=hora), tickers[c], texto))
        publico = d + (hora >= 17)
        if publico < n_pregoes:
            choque[publico, e] += EFEITO.get(tipo, 0.0)
    noticias = pd.DataFrame(noticias, columns=["id", "publicado_em", "ticker", "texto"])

    # Negociações: o fato acontece em um mês e só é divulgado até o dia 10 do seguinte.
    compra = np.zeros((n_pregoes, n_empresas))
    negocios = []
    for _ in range(int(n_pregoes * n_empresas * 0.012)):
        d, e = rng.integers(n_pregoes), rng.integers(n_empresas)
        entrega = datas[d] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=int(rng.integers(5, 11)))
        rotina = rng.random() < 0.4
        lado = 1 if rng.random() < 0.5 else -1
        volume = float(rng.lognormal(12, 1))
        negocios.append((datas[d], entrega, tickers[e], str(rng.choice(ORGAOS)),
                         "Compra" if lado > 0 else "Venda",
                         "Plano de remuneração" if rotina else "Mercado", volume))
        p = datas.searchsorted(entrega)
        if not rotina and p < n_pregoes:
            compra[p, e] += lado
    negocios = pd.DataFrame(negocios, columns=["data_negocio", "data_entrega", "ticker", "orgao",
                                               "tipo", "motivo", "volume"])

    # Efeito plantado: começa sempre no pregão SEGUINTE à divulgação.
    for h in range(1, 6):
        retorno[h:] += sinal * 0.0045 * choque[:-h]
    for h in range(6, 11):                                # vizinho sente uma semana depois
        retorno[h:] += sinal * 0.0045 * (choque @ vizinho)[:-h]
    for h in range(1, 16):
        retorno[h:] += sinal * 0.0020 * compra[:-h]

    precos = pd.DataFrame(retorno, index=datas, columns=tickers).rename_axis("data").reset_index()
    precos = precos.melt("data", var_name="ticker", value_name="retorno")
    return {"precos": precos, "negocios": negocios, "noticias": noticias,
            "conselhos": conselhos, "setores": setores}
