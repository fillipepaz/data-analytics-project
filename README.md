# Sistema de Recomendação via Teoria de Grafos (NetworkX)

Projeto de data science que aplica teoria de grafos a um problema real de recomendação de vendas, usando o dataset público [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI ML Repository).

## Ideia geral

Transações de um varejista online (Reino Unido, 2009-2011) são modeladas como um **grafo bipartido cliente-produto**. A partir dele:

1. Projetamos um **grafo de co-compra produto-produto** (peso = nº de clientes em comum).
2. Analisamos esse grafo com métricas clássicas de teoria de grafos: centralidade (grau, PageRank, betweenness aproximado), comunidades (modularidade) e estatísticas estruturais.
3. Usamos **predição de links** (heurísticas de vizinhança + classificador) sobre o grafo bipartido para recomendar produtos a clientes, com avaliação via split temporal (Precision@K, Recall@K, AUC).

## Estrutura

```
src/graph_reco/    # módulos reutilizáveis (dados, grafo, métricas, predição de links, viz)
notebooks/         # análise e narrativa, em sequência numerada (01 a 05)
tests/             # testes unitários (pytest) para as funções puras de src/
data/raw/          # dataset baixado (não versionado)
data/processed/    # dados limpos (não versionado)
```

## Como rodar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/01_eda.ipynb
```

Os notebooks devem ser executados em ordem (01 → 05); cada um persiste artefatos intermediários em `data/processed/` para o próximo.

## Testes

```bash
pytest tests/
```
