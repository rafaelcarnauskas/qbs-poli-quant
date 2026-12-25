# Rascunho da arquitetura

> Proposta em avaliação, para o time enxergar a estrutura e a dificuldade. Nenhum método está decidido.
> **Todos os dados são falsos**, gerados por `qbs/sintetico.py`. Nenhum número daqui é resultado.

## Como rodar

```
cd rascunho
pip install -r requirements.txt
python rodar.py --sem-rede     # camadas 1 e 2, segundos
python rodar.py                # inclui o grafo, cerca de 1 minuto
python rodar.py --sinal 0      # só ruído: não deveria achar nada
python -m pytest testes
```

## Arquitetura

```mermaid
flowchart LR
  A[Negociações CVM] --> F1[frente1_insiders] -->|sinais_insider| P[painel]
  B[Notícias ou fatos relevantes] --> F2[frente2_noticias] -->|eventos_noticias| P
  C[Setor, conselhos, co-menção, preços] --> F3[frente3_grafo] -->|arestas| P
  D[Preços B3] -->|precos| P
  P --> M[modelos: linear e rede com atenção] --> V[avaliacao: ablação fora da amostra]
```

| Arquivo | O que faz | O que é provisório |
|---|---|---|
| `qbs/contratos.py` | Formato das 4 tabelas e checagem | Coluna de insiders mudou em relação ao plano |
| `qbs/config.py` | Horizonte, janelas, período de teste | Todos os valores |
| `qbs/sintetico.py` | Dados falsos, com ou sem efeito plantado | Sai quando chegar dado real |
| `qbs/frente1_insiders.py` | Tira rotina, usa a data de entrega, compara com o histórico | Lista de motivos de rotina |
| `qbs/frente2_noticias.py` | Vetor, cluster e distância | TF-IDF no lugar de embeddings em português |
| `qbs/frente3_grafo.py` | Uma foto do grafo por mês | Setor sem histórico; sem fornecedores |
| `qbs/painel.py` | Junta tudo e calcula o alvo | Índice é a média simples das empresas |
| `qbs/modelos.py` | Regressão linear e uma camada de GAT | Uma camada só, sem ajuste fino |
| `qbs/avaliacao.py` | Treina no passado, testa no futuro, tira uma fonte por vez | Métricas |

## Dificuldade por parte

| Parte | Código | Dado real | Por quê |
|---|---|---|---|
| Preços e alvo | Baixa | **Média** | A B3 não ajusta por proventos. Um erro aqui estraga todas as frentes. |
| Insiders | Baixa | **Média** | O dado é aberto, mas sai por órgão e com atraso (abaixo). |
| Notícias | Média | **Alta** | O difícil é achar um arquivo histórico legal com hora de publicação. |
| Grafo | Média | **Média/alta** | Conselheiros vêm do Formulário de Referência e exigem casar nomes. Não achamos fonte pronta de fornecedores. |
| Modelo GAT | **Alta** | n/a | A rede é curta; difícil é provar que o ganho vem do grafo. |
| Avaliação | Média | n/a | Poucas datas de teste para um efeito que tende a ser pequeno. |

## O que muda no plano

**1. "Histórico de cada diretor" não sai dos dados abertos.** Conferido no arquivo de 2025 do
[VLMO](https://dados.cvm.gov.br/dataset/cia_aberta-doc-vlmo): não há coluna de pessoa, só `Tipo_Cargo`
(Conselho, Diretoria, Controlador, Conselho Fiscal, Órgão Estatutário). Por isso o rascunho troca
`n_diretores_janela` por `n_orgaos_janela` e compara com o histórico do órgão.

**2. O sinal de insider chega tarde e é concentrado.** Em 2025, compras e vendas à vista de conselho e
diretoria levaram 25 dias, na mediana, entre o negócio e a entrega (95% em até 38 dias). São 6.459
linhas de 208 empresas, e metade delas tem 9 linhas ou menos no ano. O filtro de rotina é simples: o
dado já traz `Tipo_Movimentacao` ("Compra à vista", "Ações de plano de remuneração" etc.). A data de
entrega fica em outro arquivo e entra por CNPJ, mês e versão. Falta ligar CNPJ a ticker.

**3. O grafo precisa de dois controles.** Comparar a camada 3 com a 2 não basta, porque a rede também
muda de tipo. O rascunho compara o grafo real com a mesma rede sem vizinhos e com o grafo embaralhado.
Só é ganho do grafo se bater os dois.

**4. O teste tem pouca força.** Com 40 empresas e 111 semanas de teste, o erro da correlação de ordem
(IC) já é de cerca de 0,015. Um efeito real de 0,02 não se distingue de zero. Mais empresas e mais
anos ajudam mais do que um modelo maior.

## Sugestão de ordem

1. Preços ajustados e camada 1 com o dado real da CVM.
2. Camada 2 começando pelos **fatos relevantes** (IPE da CVM), que têm data de entrega e fonte oficial.
   Raspar portais de notícia só se sobrar tempo.
3. Camada 3 só se a camada 2 estiver de pé, começando por setor e conselheiro em comum.

Se nenhuma fonte ganhar da referência, isso também responde ao case: o briefing aceita
"por que nenhuma serve".

## O que ainda não existe aqui

Coleta de qualquer dado real, ajuste por proventos, participações acima de 5%, embeddings de verdade,
nomes dos clusters, gráfico de atraso por tipo de ligação e visualizações do pitch.

## Para o time decidir

Universo de empresas, horizonte, métrica principal, período de teste e fonte de notícias.
