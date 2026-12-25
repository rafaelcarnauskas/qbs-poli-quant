"""Roda o rascunho de ponta a ponta com dados FALSOS.

    python rodar.py               efeito plantado: o código deveria achá-lo
    python rodar.py --sinal 0     só ruído: o código não deveria achar nada
    python rodar.py --sem-rede    pula a camada 3
"""
import argparse

from qbs import avaliacao, fluxo, sintetico

if __name__ == "__main__":
    arg = argparse.ArgumentParser(description="Rascunho com dados sintéticos")
    arg.add_argument("--sinal", type=float, default=1.0)
    arg.add_argument("--semente", type=int, default=7)
    arg.add_argument("--sem-rede", action="store_true")
    a = arg.parse_args()
    p = fluxo.montar_painel(sintetico.gerar(sinal=a.sinal, semente=a.semente))
    print("DADOS SINTÉTICOS: estes números testam o código, não a ideia.\n")
    print(avaliacao.ablacao(p, com_rede=not a.sem_rede).round(3).to_string())
