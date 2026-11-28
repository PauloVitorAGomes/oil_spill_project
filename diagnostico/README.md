# Scripts de diagnóstico

Estes scripts produziram as medições que sustentam a Tabela 7 do artigo, que reúne as conclusões
defendidas e depois refutadas ao longo do desenvolvimento. Não são código de produção: são a
trilha de auditoria do trabalho.

## Como rodar

A partir da raiz do projeto, com `-m` e o nome da pasta:

    python -m diagnostico.diagnostico_conjunto

## O que cada grupo investigou

| Arquivos | Para que serviu |
|---|---|
| `diagnosticar_bandas.py`, `measure_db.py` | Conferir as bandas e a escala em decibéis, antes de qualquer treino |
| `prepare_dataset.py`, `criar_nao_rotuladas.py`, `data_balanceado.py` | Montar o conjunto rotulado e os 1.050 recortes não rotulados |
| `select_masks.py`, `inspect_masks.py`, `preview_masks.py`, `selected.csv`, `selected.txt` | Selecionar e inspecionar máscaras |
| `checar_amostras.py`, `verificar_recorte.py`, `diagnostico_conjunto.py`, `figuras_qualitativas.py` | Medir a fração de óleo e descobrir que 58,7% dos recortes centrais são vazios |
| `rastrear_pipeline.py`, `probe_ssl.py`, `raio_x.py`, `fisica.py`, `diagnostico.py` | Rastrear a flag de amostragem ignorada e o comportamento do modelo semissupervisionado |
| `bootstrap.py`, `bootstrap_resultado.json` | Bootstrap do teste pareado |
| `avaliar_teste.py`, `inference.py` | Avaliação no conjunto de teste e inferência inicial, não usadas no artigo final |

Os resultados das medições estão nos arquivos JSON e nos logs de `runs/`. As imagens de conferência
estão em `docs/imagens_diagnostico/`.