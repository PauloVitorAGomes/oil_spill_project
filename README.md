# Segmentação semissupervisionada de manchas de óleo em imagens SAR Sentinel-1

Código, configurações e resultados do trabalho que compara um fatorial 2×2 de arquiteturas de
segmentação (ResNet34 e SegFormer-B2 cruzados com UNet e DeepLabV3+) e aplica Mean Teacher com
seleção de pseudo-rótulos por incerteza sobre a variante A2b.

## Resultado principal

Na avaliação por imagem inteira, com 30 cenas emparelhadas e três sementes de cada lado, o modelo
semissupervisionado supera o melhor supervisionado em 0,0675 de IoU, com intervalo de confiança de
95% de [+0,0160; +0,1227] e p = 0,0090, vencendo 20 das 30 cenas.

O desvio entre sementes do modelo semissupervisionado é de 0,0725, praticamente igual ao efeito, e
por isso o ganho não é considerado confiável para implantação.

O achado mais robusto é metodológico: a métrica de recorte central não prevê o desempenho em cena
completa. As três sementes do modelo semissupervisionado têm desvio de 0,0121 no recorte central e
de 0,0725 na imagem inteira, um fator de seis.

## Estrutura

    train.py                 treino supervisionado e semissupervisionado
    avaliar_pareado.py       teste pareado por cena, com bootstrap
    avaliar_inteira.py       avaliação na imagem inteira
    requirements.txt         dependências
    data/                    pacote Python de carregamento de dados
    models/                  codificadores e decodificadores
    utils/                   métricas, perdas, média móvel, incerteza
    config/                  arquivos de configuração das execuções
    runs/                    logs, configurações usadas e métricas por execução
    per_image/               IoU por imagem de cada execução (JSON)
    figuras/                 painéis qualitativos das cenas
    analise/                 scripts que geraram as figuras e a contagem do artigo
    diagnostico/             scripts de investigação que sustentam a Tabela 7

## Como reproduzir

Criar o ambiente e instalar as dependências:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Treinar o baseline supervisionado com amostragem balanceada:

    python train.py --config config/default.yaml --stage sup --encoder resnet34 --decoder deeplabv3plus --tag A1b_bal --seed 42 --sampling bal

Treinar o modelo semissupervisionado:

    python train.py --config config/ssl_v3.yaml --stage ssl --encoder mit_b2 --decoder deeplabv3plus --tag A3Uv3_s42 --seed 42 --sampling bal

Avaliar e comparar por cena:

    python avaliar_pareado.py --grupo A1b_bal --runs runs/A1b_bal runs/A1b_bal_s2026 runs/A1b_bal_s7777
    python avaliar_pareado.py --grupo A3Uv3 --runs runs/A3Uv3_s42 runs/A3Uv3_s2026 runs/A3Uv3_s7777
    python avaliar_pareado.py --comparar A3Uv3 A1b_bal

Gerar o painel qualitativo de uma cena:

    python -m analise.visualizar_painel --listar
    python -m analise.visualizar_painel --ids 14 18

## Dados

As imagens não estão neste repositório por tamanho. O conjunto vem do acervo IPICYT, publicado no
Zenodo em três partes:

- Part I: imagens de treino e validação com máscaras de óleo
- Part II: imagens sem óleo e look-alikes
- Part III: imagens de teste

Este trabalho usou as 150 imagens com máscara de óleo do Part I, em Sigma0 e decibéis, e 1.050
recortes não rotulados do mesmo acervo.

A partição é de 120 imagens para treino e 30 para validação, fixa em todas as execuções, identificada
pela impressão digital `814b38785946`. Não há conjunto de teste independente: o Part III foi baixado
mas não foi avaliado.

Coloque os dados em `data/ipicyt/` e os recortes não rotulados em `data/br_unlabeled/`, e ajuste os
caminhos em `config/default.yaml` e `config/ssl_v3.yaml`.

## Onde estão os resultados

- `per_image/` tem o IoU por imagem de cada execução, em JSON. É a fonte de todos os testes pareados.
- `runs/<tag>/` tem `train.log`, `config_used.yaml` e `best_metrics.json` de cada execução.
- `figuras/` tem os painéis qualitativos.

Os pesos dos modelos (`*.pt`) não estão versionados, mas podem ser regerados com os comandos acima.

## Ambiente

Treinamento em CPU, com cerca de 42 minutos por execução supervisionada e cerca de 2 horas por
execução semissupervisionada. 30 épocas, lote de tamanho 2, oito passadas de MC dropout.