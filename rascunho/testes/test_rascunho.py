import numpy as np
import pandas as pd
import pytest

from qbs import avaliacao, config, contratos, fluxo, frente1_insiders, sintetico


@pytest.fixture(scope="module")
def brutos():
    return sintetico.gerar(sinal=1.0)


@pytest.fixture(scope="module")
def painel(brutos):
    return fluxo.montar_painel(brutos)


def test_futuro_nao_muda_o_passado(brutos, painel):
    """Troca tudo o que vem depois de uma data de corte e confere as features até ela."""
    c = 900
    corte = painel.pregoes[c]
    outro = sintetico.gerar(sinal=1.0, semente=99)
    misto = dict(brutos)
    for nome, col in [("precos", "data"), ("negocios", "data_entrega"), ("noticias", "publicado_em")]:
        limite = corte + pd.Timedelta(hours=config.HORA_CORTE) if nome == "noticias" else corte
        a, b = brutos[nome], outro[nome].copy()
        if nome == "noticias":
            b["id"] += 10**6
        antes = a[col] < limite if nome == "noticias" else a[col] <= limite
        depois = b[col] >= limite if nome == "noticias" else b[col] > limite
        misto[nome] = pd.concat([a[antes], b[depois]], ignore_index=True)
    novo = fluxo.montar_painel(misto)

    for fonte in painel.blocos:
        np.testing.assert_allclose(novo.blocos[fonte][:c + 1], painel.blocos[fonte][:c + 1], atol=1e-9)
        assert not np.allclose(novo.blocos[fonte][c + 1:], painel.blocos[fonte][c + 1:])
    ate = painel.datas <= c
    np.testing.assert_allclose(novo.arestas[ate], painel.arestas[ate], atol=1e-9)


def test_alvo_comeca_depois_da_previsao(brutos, painel):
    r = brutos["precos"].pivot(index="data", columns="ticker", values="retorno").to_numpy()
    r = r - r.mean(axis=1, keepdims=True)
    t = painel.datas[10]
    np.testing.assert_allclose(painel.alvo[t], r[t + 1:t + 1 + config.HORIZONTE].sum(axis=0))


def test_insider_so_aparece_na_entrega_e_sem_rotina(brutos, painel):
    n = brutos["negocios"]
    s = frente1_insiders.montar(n, painel.pregoes)
    dentro = n["data_entrega"] <= painel.pregoes[-1]
    assert len(s) == (dentro & (n["motivo"] == "Mercado")).sum()
    m = s.merge(n, on=["ticker", "tipo", "volume"])
    assert len(m) == len(s) and (m["data"] >= m["data_entrega"]).all()


def test_blocos_andam_para_frente():
    for treino, teste in avaliacao.blocos_no_tempo(200):
        assert treino.max() < teste.min()


def test_contrato_recusa_tabela_incompleta():
    with pytest.raises(ValueError, match="retorno"):
        contratos.validar("precos", pd.DataFrame({"data": [], "ticker": []}))


def test_acha_sinal_plantado(painel):
    r = avaliacao.ablacao(painel, com_rede=False)["ic"]
    assert r["linear: insiders + notícias"] > r["linear: só preço"] + 0.03


def test_nao_acha_sinal_em_ruido():
    ics = [avaliacao.ablacao(fluxo.montar_painel(sintetico.gerar(sinal=0.0, semente=s)),
                             com_rede=False).loc["linear: insiders + notícias", "ic"]
           for s in range(5)]
    assert abs(np.mean(ics)) < 0.02
