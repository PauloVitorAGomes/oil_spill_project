# Segmentação Semissupervisionada de Manchas de Óleo em Imagens SAR Sentinel-1

[Ler o projeto completo (PDF)](latex/main.pdf)

Código, configurações, pipeline DVC e resultados do estudo que compara um fatorial $2\times 2$ de arquiteturas de segmentação (`ResNet34` e `SegFormer-B2` cruzados com `UNet` e `DeepLabV3+`), isola o controle supervisionado balanceado (`A2b_bal`), aplica enriquecimento textural via GLCM (`[VV, Homogeneity, Variance]`), pré-treinamento autossupervisionado Masked Image Modeling (`SimMIM`) e Mean Teacher com seleção de pseudo-rótulos por incerteza (`MC dropout`).

---

## 1. Download e Preparação dos Dados (Zenodo)

Os dados provêm do acervo público **IPICYT Sentinel-1 SAR Oil Spill Dataset (Part I)**, disponível no Zenodo:
- **Link oficial do dataset (Part I):** [https://zenodo.org/records/8346860](https://zenodo.org/records/8346860)

Baixe os dois arquivos compactados do Part I no Zenodo:
- `01_Train_Val_Oil_Spill_images.7z` (1.200 imagens SAR Sentinel-1 em $\sigma^0$ e decibéis)
- `01_Train_Val_Oil_Spill_mask.7z` (1.200 máscaras binárias de referência)

### Opção A — Extrair dentro de `data/raw/` (Recomendado)

Extraia os dois arquivos `.7z` em `data/raw/` para que fiquem com a estrutura padrão do Zenodo:

```text
data/raw/
├── 01_Train_Val_Oil_Spill_images/
│   └── Oil/
│       ├── 00000.tif ... 01336.tif
└── 01_Train_Val_Oil_Spill_mask/
    └── Mask_oil/
        ├── 00000.tif ... 01336.tif
```

Em seguida, monte a partição oficial do artigo (150 imagens rotuladas de `diagnostico/selected.txt` divididas em 120 treino / 30 validação com hash `814b38785946`, e 1.050 imagens não rotuladas):

```bash
python prepare_dataset.py
```

### Opção B — Dados extraídos em outro diretório ou disco externo

Caso tenha extraído os arquivos do Zenodo em qualquer outro diretório, basta passar `--data-root` ou definir a variável de ambiente `OIL_SPILL_DATA_DIR` (sem precisar editar nenhum arquivo do repositório):

```bash
# Linux / macOS:
export OIL_SPILL_DATA_DIR="/caminho/para/pasta_extraida_do_zenodo"
python prepare_dataset.py

# Windows (PowerShell):
$env:OIL_SPILL_DATA_DIR="D:\caminho\para\pasta_extraida_do_zenodo"
python prepare_dataset.py
```

O script cria hardlinks/symlinks instantâneos em `data/ipicyt/{images,masks}` e `data/br_unlabeled/` e verifica automaticamente a impressão digital `814b38785946` e as 30 cenas de validação:

```bash
python avaliar_pareado.py --verificar-referencia
```

---

## 2. Instalação do Ambiente

```bash
python3 -m venv .venv
source .venv/bin/activate   # No Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 3. Reprodução Completa (via DVC ou Linha de Comando)

O repositório inclui um arquivo [`dvc.yaml`](dvc.yaml) que documenta e automatiza todo o grafo de execução (preparação dos links $\rightarrow$ extração GLCM $\rightarrow$ pré-treino SimMIM $\rightarrow$ treino e avaliação pareada dos 4 braços sobre `A2b`).

Se você utiliza [DVC (Data Version Control)](https://dvc.org/):

```bash
dvc repro
```

Ou execute cada etapa diretamente via Python:

### 3.1. Baselines Originais do Artigo (`A1b_bal` e `A3Uv3`)

```bash
# Baseline supervisionado ResNet34 + DeepLabV3+ com amostragem balanceada (3 seeds)
for s in 42 2026 7777; do
  python train.py --config config/default.yaml --stage sup --encoder resnet34 --decoder deeplabv3plus --tag A1b_bal_s${s} --seed ${s} --sampling bal
done

# Modelo semissupervisionado Mean Teacher A3Uv3 (3 seeds)
for s in 42 2026 7777; do
  python train.py --config config/ssl_v3.yaml --stage ssl --encoder mit_b2 --decoder deeplabv3plus --tag A3Uv3_s${s} --seed ${s} --sampling bal
done
```

### 3.2. Extensão Experimental sobre `A2b` (`A2b_bal`, `GLCM`, `SimMIM` e `A3Uv3 + MIM`)

```bash
# 1. Pré-computar offline os canais [VV, Homogeneity, Variance] via GLCM (janela 9x9, 32 níveis) em data/processed_glcm/
python precompute_glcm.py --vv-band 2

# 2. Pré-treinar o encoder SegFormer-B2 via SimMIM (65% máscara 16x16, perda L1 nos pixels mascarados)
python pretrain_simmim.py --epochs 30 --samples-per-epoch 120 --batch-size 2 --patch-size 128 --mask-patch 16 --mask-ratio 0.65

# 3. Treinar e avaliar em cena inteira os 4 braços nas 3 seeds (42, 2026, 7777) com bootstrap pareado (10.000 reamostragens)
python run_extensao_a2b.py --parallel 2 --threads 6
```

---

## 4. Resultados Principais (Avaliação Pareada em Cena Completa, 30 Cenas, 3 Seeds)

| Configuração | Arquitetura / Entrada / Inicialização | Patch Central ($128\times128$) | Cena Inteira ($2048\times2048$) | $\Delta$ vs. `A1b_bal` (IC 95% Bootstrap) | $p_{\text{boot}}$ / $p_{\text{seed}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `A1b_bal` | `ResNet34 + DeepLabV3+` (`[VH, VV]`, ImageNet) | $0,5914 \pm 0,0743$ | $0,5830 \pm 0,0420$ | --- | --- |
| `A3Uv3` | `SegFormer-B2 + DeepLabV3+` + Mean Teacher (`[VH, VV]`, ImageNet) | $0,7767 \pm 0,0122$ | $0,6505 \pm 0,0725$ | $+0,0675$ $[+0,0160; +0,1227]$ | $0,0090$ / $0,2355$ |
| `A2b_bal` | `SegFormer-B2 + DeepLabV3+` (`[VH, VV]`, ImageNet) | $0,7886 \pm 0,0161$ | **$0,6716 \pm 0,0287$** | $+0,0886$ $[+0,0446; +0,1372]$ | $<0,0001$ / $0,0391$ |
| `A2b_bal + GLCM` | `SegFormer-B2 + DeepLabV3+` (`[VV, Homog, Var]`, ImageNet) | $0,8034 \pm 0,0147$ | $0,6648 \pm 0,0080$ | $+0,0818$ $[+0,0270; +0,1388]$ | $0,0030$ / $0,0295$ |
| `A2b_bal + MIM` | `SegFormer-B2 + DeepLabV3+` (`[VV, Homog, Var]`, SimMIM) | $0,7915 \pm 0,0157$ | $0,6512 \pm 0,0076$ | $+0,0682$ $[+0,0130; +0,1264]$ | $0,0160$ / $0,0503$ |
| `A3Uv3 + MIM` | `SegFormer-B2 + DeepLabV3+` + Mean Teacher (`[VV, Homog, Var]`, SimMIM) | **$0,8044 \pm 0,0111$** | $0,6669 \pm 0,0142$ | $+0,0839$ $[+0,0272; +0,1430]$ | $0,0034$ / $0,0305$ |

---

## 5. Estrutura do Repositório

```text
train.py                 treino supervisionado e semissupervisionado original
avaliar_pareado.py       teste pareado por cena completa, com bootstrap
avaliar_inteira.py       comparação entre avaliação por patch central e cena inteira
prepare_dataset.py       montagem multiplataforma (Windows/macOS/Linux) dos dados do Zenodo (8346860)
precompute_glcm.py       pré-cálculo vetorizado de [VV, Homogeneity, Variance] via GLCM 9x9
pretrain_simmim.py       pré-treinamento autossupervisionado SimMIM no encoder SegFormer-B2
train_extensao_a2b.py    treino modular para A2b_bal, GLCM, SimMIM e A3Uv3 + MIM
avaliar_extensao_a2b.py  avaliação em cena inteira e consolidação estatística (CSV/JSON)
run_extensao_a2b.py      orquestrador dos 4 braços experimentais (3 seeds cada)
dvc.yaml                 pipeline DVC reprodutível
requirements.txt         dependências Python
data/                    pacote Python de carregamento de dados
models/                  codificadores e decodificadores
utils/                   métricas, perdas, média móvel exponencial (EMA), incerteza
config/                  arquivos YAML de configuração (caminhos relativos portáveis)
runs/                    logs, configurações usadas e métricas por execução
per_image/               IoU por imagem de cada execução (JSON e tabelas CSV consolidadas)
figuras/                 painéis qualitativos das cenas
analise/                 scripts de geração de figuras e contagem de cobertura
diagnostico/             scripts de auditoria empírica que sustentam a Tabela 7
```
