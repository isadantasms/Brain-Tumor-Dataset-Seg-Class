# Brain Tumor MRI — Classificação Guiada por Segmentação (`SegFormer-B0` + `ConvNeXt-Atto`)

Projeto final de pesquisa e extensão desenvolvido no âmbito do **LIPAI Onboarding** (**Laboratório de Inteligência Artificial e Pesquisa Aplicada — FACOM/UFU**). Este repositório apresenta um pipeline reprodutível de Visão Computacional Médica em Ressonância Magnética (MRI) encefálica, investigando sob protocolo controlado e múltiplas sementes aleatórias o impacto da segmentação semântica prévia da região tumoral (**ROI**) sobre o desempenho de classificadores leves.

---

## 🎯 Pergunta Central e Hipóteses Científicas

> **Pergunta Central:** *A utilização de regiões de interesse (ROIs) identificadas automaticamente por modelos de segmentação semântica melhora o desempenho de modelos leves de classificação de tumores cerebrais em MRI em comparação com a utilização da imagem completa?*

* **Hipótese Alternativa ($H_1$):** A classificação guiada pela segmentação apresenta desempenho superior à classificação baseada na imagem completa, considerando a **F1-macro** como métrica principal sobre o mesmo conjunto de teste independente ($N = 329$).
* **Hipótese Nula ($H_0$):** A abordagem guiada pela segmentação **não** apresenta **F1-macro** superior à abordagem baseada na imagem completa.

---

## 🧠 Dataset Oficial e Protocolo Experimental (*Zero Data Leakage*)

* **Dataset:** *Brain Tumor Dataset: Segmentation & Classification* — conjunto oficial contendo **2.192 imagens de MRI pareadas (`100%`) com máscaras binárias de lesão**, distribuídas em **3 classes clínicas**:
  * **Glioma:** `554` imagens (`25,27%`)
  * **Meningioma** *(classe de interesse)*: `708` imagens (`32,30%`)
  * **Pituitary tumor:** `930` imagens (`42,43%`)
* **Particionamento Único e Congelado (`data/splits.csv`):** Divisão estratificada fixa `70% / 15% / 15%` (`random_state = 42`), compartilhada integralmente entre as Etapas 1, 2 e 3:
  * **Treinamento (`train`):** `1.534` imagens (`Glioma: 388`, `Meningioma: 495`, `Pituitary: 651`)
  * **Validação (`val`):** `329` imagens (`Glioma: 83`, `Meningioma: 106`, `Pituitary: 140`)
  * **Teste (`test`):** `329` imagens (`Glioma: 83`, `Meningioma: 107`, `Pituitary: 139`)
* **Múltiplas Sementes e Hardware:** `3` execuções independentes por configuração (`SEEDS = [42, 123, 2024]`) em GPU **NVIDIA Tesla T4**, reportando **Média ± Desvio Padrão (DP)**.
* **Prevenção Estrita de Vazamento:**
  * Pesos por classe (`Glioma: 1,3179`, `Meningioma: 1,0330`, `Pituitary: 0,7855`) calculados **somente sobre o treino**.
  * *Data augmentation* aplicado apenas no treino; seleção do melhor *checkpoint* via *Early Stopping* (`paciência = 10`) monitorando exclusivamente a partição de validação.
  * Na **Etapa 3**, os recortes de treino, validação e teste são extraídos das **máscaras previstas** pelo `SegFormer-B0` da própria semente (eliminando *domain shift*), acompanhados de um **Experimento de Controle no Teste com máscara real (GT)** e de um **Experimento Complementar com preservação de contexto craniano (*Soft-ROI*)**.

---

## 📊 Resultados Experimentais no Conjunto de Teste ($N = 329$)

### 1. Etapa 1 — Classificação Baseline em Imagem Completa (`ConvNeXt-Atto`, $224 \times 224$)

| Execução | Parâmetros | Melhor Época | Acurácia (%) | Precisão Macro (%) | Revocação Macro (%) | F1-Macro | AUC-ROC Macro | AUC Meningioma |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 42** | 3,38 M | 45 | 96,05% | 95,42% | 95,80% | 0,9559 | 0,9771 | 0,9688 |
| **Seed 123** | 3,38 M | 19 | 94,22% | 93,57% | 93,88% | 0,9372 | 0,9828 | 0,9771 |
| **Seed 2024** | 3,38 M | 28 | 94,83% | 94,05% | 94,61% | 0,9428 | 0,9712 | 0,9515 |
| **Média ± DP** | **3,38 M** | **30,7 ± 13,2** | **95,03% ± 0,93%** | **94,35% ± 0,96%** | **94,76% ± 0,97%** | **0,9453 ± 0,0096** | **0,9770 ± 0,0058** | **0,9658 ± 0,0131** |

#### Curvas de Aprendizado e Matrizes de Confusão — Etapa 1 (3 Sementes)
![Curvas P1 3 Seeds](results/figures/curvas_aprendizado_p1_3seeds.png)
![Matrizes de Confusão P1 3 Seeds](results/figures/matrizes_confusao_p1_teste_3seeds.png)

---

### 2. Etapa 2 — Segmentação Semântica Tumoral (`SegFormer-B0`, `nvidia/mit-b0`, $256 \times 256$)

| Execução | Parâmetros | Melhor Época | Dice Total | IoU Total | Dice Glioma | Dice Meningioma | Dice Pituitary | Inferência (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 42** | 3,71 M | 31 | 0,8101 | 0,7152 | 0,7927 | 0,7578 | 0,8607 | 1,58 ms |
| **Seed 123** | 3,71 M | 43 | 0,8232 | 0,7295 | 0,8234 | 0,7566 | 0,8743 | 1,60 ms |
| **Seed 2024** | 3,71 M | 43 | 0,8161 | 0,7229 | 0,8151 | 0,7607 | 0,8594 | 1,50 ms |
| **Média ± DP** | **3,71 M** | **39,0 ± 6,9** | **0,8165 ± 0,0066** | **0,7225 ± 0,0072** | **0,8104 ± 0,0159** | **0,7584 ± 0,0021** | **0,8648 ± 0,0083** | **1,56 ± 0,05 ms** |

*(Nota: Como todas as 2.192 imagens possuem lesão tumoral delineada, métricas de máscaras reais vazias são reportadas como `N/A` na planilha oficial [`results/spreadsheets/P2_segmentacao.xlsx`](results/spreadsheets/P2_segmentacao.xlsx)).*

#### Curvas de Aprendizado e Sobreposições no Teste — Etapa 2 (VP = Verde | FP = Vermelho | FN = Azul)
![Curvas SegFormer 3 Seeds](results/figures/segformer_curvas_aprendizado_3seeds.png)
![Sobreposições SegFormer Teste](results/figures/painel_sobreposicoes_teste_seed42.png)

---

### 3. Etapa 3 — Classificação Guiada por Segmentação (`SegFormer-B0` $\rightarrow$ ROI $+15\%$ $\rightarrow$ `ConvNeXt-Atto`)

O pipeline completo da Etapa 3 ([`notebooks/P3_Classificacao_Guiada_ConvNeXt_Atto.ipynb`](notebooks/P3_Classificacao_Guiada_ConvNeXt_Atto.ipynb)) avalia três regimes pareados por semente (`42, 123, 2024`) frente à Etapa 1:

1. **Etapa 3 Padrão (Recorte Isotrópico ROI Prevista + 15% de margem):** filtragem de micro-artefatos isolados + janela quadrada centrada envolvendo todos os componentes tumorais previstos com `+15%` de margem limitada às bordas $\rightarrow 224 \times 224$ (preservando a geometria tumoral sem distorção de *aspect ratio*).
2. **Experimento de Controle (Recorte ROI Real / GT + 15%):** avalia o mesmo classificador sobre recortes da máscara *Ground Truth* no teste, isolando o impacto de imprecisões de borda da segmentação.
3. **Experimento Complementar (*Soft-ROI Attention* com Contexto Craniano):** pondera a imagem `224 × 224` mantendo `100%` do sinal na ROI prevista (+15%) e atenuando o fundo externo (`0,35`), preservando marcos anatômicos críticos em MRI cerebral (como a sela túrcica nos tumores hipofisários e a inserção meníngea nos meningiomas).

* **Análise Estatística Pareada:** cálculo de $\Delta$ F1-macro (`P3 − P1`), **IC 95% por bootstrap pareado (`1.000` reamostragens)** e **teste de McNemar ($\alpha = 0,05$)**, exportando automaticamente `P3_guiada.xlsx` e `P4_por_imagem.xlsx` (cruzando transições `acerto → erro` e `erro → acerto` com `Dice` e `IoU` por imagem).

---

## 📂 Estrutura do Repositório

```text
Brain-Tumor-Dataset-Seg-Class/
├── README.md                                          # Documentação científica consolidada (Etapas 1, 2 e 3)
├── requirements.txt                                   # Versões exatas do ambiente experimental (Colab GPU T4)
├── .gitignore                                         # Ignora pesos (.pth), zips pesados, datasets e caches
├── data/
│   └── splits.csv                                     # Particionamento estratificado único 70/15/15 (2.192 imagens)
├── notebooks/
│   ├── P1_Classificacao_ConvNeXt_Atto.ipynb           # Etapa 1: Classificação em imagem completa (3 seeds)
│   ├── P2_Segmentacao_SegFormer.ipynb                 # Etapa 2: Segmentação binária com SegFormer-B0 (3 seeds)
│   └── P3_Classificacao_Guiada_ConvNeXt_Atto.ipynb    # Etapa 3: ROIs previstos + Controle GT + Soft-ROI + McNemar
├── results/
│   ├── spreadsheets/
│   │   ├── P1_classificacao.xlsx                      # Métricas por semente + Média/DP da Etapa 1
│   │   ├── P2_segmentacao.xlsx                        # Métricas Dice/IoU globais e por classe da Etapa 2
│   │   ├── P3_guiada.xlsx                             # Métricas P3 Padrão, Controle GT, Soft-ROI e estatística
│   │   └── P4_por_imagem.xlsx                         # Auditoria por imagem (P1 vs P3, Dice, IoU e decisões)
│   └── figures/
│       ├── curvas_aprendizado_p1_3seeds.png           # Curvas de Loss e F1-Macro de validação (P1)
│       ├── matrizes_confusao_p1_teste_3seeds.png      # Matrizes de confusão no teste das 3 seeds (P1)
│       ├── segformer_curvas_aprendizado_3seeds.png    # Curvas de Loss e Dice de validação (P2)
│       ├── painel_sobreposicoes_teste_seed42.png      # Sobreposições VP/FP/FN no conjunto de teste (P2)
│       ├── painel_comparativo_3seeds_teste.png        # Consistência entre sementes na segmentação (P2)
│       └── painel_piores_casos_teste_seed42.png       # Análise crítica de falhas na segmentação (P2)
└── docs/
    ├── reorganizar_drive_colab.py                     # Script de organização automática da pasta do Google Drive
    └── notion_template.md                             # Resumo executivo, Lab Log e checklist da Semana 4
```

---

## ☁️ Pesos Treinados (`.pth`), Recortes ROIs e Dataset no Google Drive

Os arquivos binários de grande porte (`DATASET/Segmentation/`, *checkpoints* `.pth` das 3 sementes de P1/P2/P3, `mascaras_previstas_teste_p2.zip` e `recortes_roi_seed*.zip`) são mantidos no **Google Drive do Projeto** estruturado em `00_Dataset_e_Splits/` a `04_Artigo_e_Apresentacao/`:

* 🔗 **Acesso ao Google Drive (`Brain_Tumor_Project`):** *Solicitar link compartilhado ou configurar `BT_PROJECT_DIR` no Google Colab apontando para `MyDrive/Brain_Tumor_Project`.*

---

## 🛠️ Tecnologias e Reprodutibilidade

* **Ambiente:** Python `3.13`, PyTorch `2.14.1+cu130`, Torchvision `0.29.1`, `timm 1.0.31`, Hugging Face `transformers 5.24.1`, Scikit-Learn `1.6.1`, SciPy `1.16.3`.
* **Instalação local:**
  ```bash
  git clone https://github.com/isadantasms/Brain-Tumor-Dataset-Seg-Class.git
  cd Brain-Tumor-Dataset-Seg-Class
  pip install -r requirements.txt
  ```
