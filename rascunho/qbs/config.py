"""Escolhas que o time ainda precisa fechar. Todos os valores aqui são provisórios."""

HORIZONTE = 5            # pregões à frente (1 semana); o plano cita 1 dia, 1 semana e 1 mês
PASSO = 5                # uma previsão a cada 5 pregões, para os alvos não se sobreporem
HORA_CORTE = 17          # notícia publicada a partir desta hora só vale no pregão seguinte

JANELA_INSIDER = 21      # pregões em que uma negociação divulgada continua "valendo"
JANELA_NOTICIA = 5
JANELA_COMENCAO = 126
JANELA_CORRELACAO = 126

N_CLUSTERS = 6
ATRASOS = (0, 5, 10)     # defasagens, em pregões, com que o modelo vê os vizinhos

INICIO_TESTE = 0.5       # primeira metade do período só treina
N_BLOCOS = 3             # blocos de teste seguidos, retreinando antes de cada um
SEMENTES = (0, 1, 2)     # a rede é treinada com cada semente e as previsões viram média
