# Brain Tumor MRI — Classificação Guiada por Segmentação (`SegFormer-B0` + `ConvNeXt-Atto`)

Repositório oficial do projeto final desenvolvido no âmbito do **LIPAI Onboarding 2S-2026** (**Laboratório de Inteligência Artificial e Pesquisa Aplicada — FACOM/UFU**). Este estudo avalia rigorosamente, sob condições experimentais controladas e múltiplas sementes aleatórias, o impacto do recorte automático de regiões de interesse (**ROIs**) guiado por segmentação semântica na classificação multiclasse de tumores cerebrais em imagens de Ressonância Magnética (MRI).

---

## 🎯 Pergunta Central e Hipóteses Científicas

> **Pergunta Central:** *A utilização de regiões de interesse (ROIs) identificadas automaticamente por modelos de segmentação semântica melhora o desempenho de modelos leves de classificação de tumores cerebrais em MRI em comparação com a utilização da imagem completa?*

* **Hipótese Alternativa ($H_1$):** A classificação guiada pela segmentação apresenta desempenho superior à classificação baseada na imagem completa, considerando a **F1-macro** como métrica principal sobre o mesmo conjunto de teste independente ($N = 329$).
* **Hipótese Nula ($H_0$):** A abordagem guiada pela segmentação **não** apresenta **F1-macro** superior à abordagem baseada na imagem completa.
* **Desfecho Empírico:** **$H_0$ não rejeitada.** No recorte guiado estrito (`BBox + 15%`), a remoção de marcos anatômicos cranianos globais (sela túrcica, meninges e topografia lobar) reduziu significativamente a F1-macro (`0,8145 ± 0,0342` vs. `0,9453 ± 0,0096` na imagem inteira; $p < 0,001$ no teste de McNemar), mesmo sob máscaras reais perfeitas no experimento de controle (`0,8349 ± 0,0141`). Quando o contexto anatômico craniano é preservado por atenção espacial suave (*Soft-ROI*, `0,9291 ± 0,0041`), a degradação é mitigada em `+11,46` pontos percentuais de F1-macro.

---

## 🧠 Dataset Oficial e Protocolo Experimental (*Zero Data Leakage*)

* **Dataset:** *Brain Tumor Dataset: Segmentation & Classification* — **2.192 imagens de MRI pareadas (`100%`) com máscaras binárias de lesão**, distribuídas em **3 classes clínicas**:
  * **Glioma:** `554` imagens (`25,27%`)
  * **Meningioma** *(classe de interesse)*: `708` imagens (`32,30%`)
  * **Pituitary tumor:** `930` imagens (`42,43%`)
* **Particionamento Único e Congelado ([`data/splits.csv`](data/splits.csv)):** Divisão estratificada fixa `70% / 15% / 15%` (`random_state = 42`, assinatura SHA-256 `b2853ca31d1d1bf6`), compartilhada sem alterações entre todas as etapas:
  * **Treinamento (`train`):** `1.534` imagens (`Glioma: 388`, `Meningioma: 495`, `Pituitary: 651`)
  * **Validação (`val`):** `329` imagens (`Glioma: 83`, `Meningioma: 106`, `Pituitary: 140`)
  * **Teste (`test`):** `329` imagens (`Glioma: 83`, `Meningioma: 107`, `Pituitary: 139`)
* **Reprodutibilidade e Pareamento por Semente:** `3` execuções independentes por etapa (`SEEDS = [42, 123, 2024]`) em GPU **NVIDIA Tesla T4**, pareando individualmente o segmentador `best_segformer_b0_seed{s}.pth` ao classificador da mesma semente $s$, permitindo mensurar a propagação real da variabilidade da segmentação sobre a classificação.

---

## 📊 Resultados Consolidados no Conjunto de Teste ($N = 329$)

### 1. Etapa 1 — Classificação Baseline em Imagem Completa (`ConvNeXt-Atto`, $224 \times 224$)
Planilha oficial: [`results/spreadsheets/P1_classificacao.xlsx`](results/spreadsheets/P1_classificacao.xlsx)

| Execução | Parâm. | Época | Acurácia (%) | Acur. Bal. (%) | F1-Macro | F1 Glioma | F1 Meningioma | F1 Pituitary | AUC Macro | Inferência |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 42** | 3,38 M | 45 | 96,05% | 95,80% | 0,9559 | 0,9294 | 0,9528 | 0,9855 | 0,9771 | 1,44 ms |
| **Seed 123** | 3,38 M | 19 | 94,22% | 93,88% | 0,9372 | 0,9048 | 0,9395 | 0,9673 | 0,9828 | 1,44 ms |
| **Seed 2024** | 3,38 M | 28 | 94,83% | 94,61% | 0,9428 | 0,9070 | 0,9434 | 0,9781 | 0,9712 | 1,44 ms |
| **Média ± DP** | **3,38 M** | **30,7 ± 13,2** | **95,03 ± 0,93%** | **94,76 ± 0,97%** | **0,9453 ± 0,0096** | **0,9137 ± 0,0136** | **0,9453 ± 0,0068** | **0,9770 ± 0,0092** | **0,9770 ± 0,0058** | **1,44 ± 0,00 ms** |

![Matrizes de Confusão P1 3 Seeds](results/figures/matrizes_confusao_p1_teste_3seeds.png)

---

### 2. Etapa 2 — Segmentação Semântica Tumoral (`SegFormer-B0`, `nvidia/mit-b0`, $256 \times 256$)
Planilha oficial: [`results/spreadsheets/P2_segmentacao.xlsx`](results/spreadsheets/P2_segmentacao.xlsx)

| Execução | Parâm. | Época | Dice Total | Dice s/ Vazias | IoU Total | Dice Glioma | Dice Meningioma | Dice Pituitary | FP s/ Lesão | Inferência |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 42** | 3,71 M | 31 | 0,8101 | N/A | 0,7152 | 0,7927 | 0,7578 | 0,8607 | N/A | 1,58 ms |
| **Seed 123** | 3,71 M | 43 | 0,8232 | N/A | 0,7295 | 0,8234 | 0,7566 | 0,8743 | N/A | 1,60 ms |
| **Seed 2024** | 3,71 M | 43 | 0,8161 | N/A | 0,7229 | 0,8151 | 0,7607 | 0,8594 | N/A | 1,50 ms |
| **Média ± DP** | **3,71 M** | **39,0 ± 6,9** | **0,8165 ± 0,0066** | **N/A** | **0,7225 ± 0,0072** | **0,8104 ± 0,0159** | **0,7584 ± 0,0021** | **0,8648 ± 0,0083** | **N/A** | **1,56 ± 0,05 ms** |

![Sobreposições SegFormer Teste](results/figures/painel_sobreposicoes_teste_seed42.png)

---

### 3. Etapa 3 — Comparação Pareada: Imagem Inteira × Guiada por Segmentação
Planilhas oficiais: [`results/spreadsheets/P3_guiada.xlsx`](results/spreadsheets/P3_guiada.xlsx) e [`results/spreadsheets/P4_por_imagem.xlsx`](results/spreadsheets/P4_por_imagem.xlsx)

| Abordagem (Média ± DP, 3 Seeds) | Acurácia (%) | Acur. Bal. (%) | F1-Macro | $\Delta$ F1 vs. P1 | Rev. Glioma (%) | Rev. Meningioma (%) | Rev. Pituitary (%) | McNemar ($p$-valor) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Etapa 1: Imagem Inteira** | **95,03 ± 0,93%** | **94,76 ± 0,97%** | **0,9453 ± 0,0096** | — | **93,57 ± 1,84%** | **94,08 ± 0,54%** | **96,64 ± 1,10%** | — |
| **Etapa 3: Recorte Previsto (+15%)** | 82,77 ± 3,00% | 81,73 ± 3,53% | 0,8145 ± 0,0342 | `-0,1308 ± 0,0330` | 73,90 ± 6,85% | 84,74 ± 3,89% | 86,57 ± 1,10% | $p \le 10^{-6}$ ( todas ) |
| **Controle: Recorte Máscara Real (GT)** | 84,60 ± 1,27% | 83,85 ± 1,47% | 0,8349 ± 0,0141 | `-0,1104 ± 0,0205` | 77,51 ± 2,51% | 87,23 ± 2,35% | 86,81 ± 1,10% | $p < 10^{-4}$ ( todas ) |
| **Complementar: Soft-ROI (+Contexto)** | 93,51 ± 0,35% | 93,09 ± 0,24% | 0,9291 ± 0,0041 | `-0,0162 ± 0,0127` | 90,36 ± 2,08% | 93,46 ± 1,62% | 95,44 ± 0,83% | $p = 0,049 / 1,00 / 0,30$ |

#### Intervalos de Confiança de 95% (*Bootstrap* Pareado 1.000×) e McNemar por Semente (P3 Recorte Previsto vs. P1):
* **Seed 42:** $\Delta\text{F1} = -0,1200$ (`IC 95%: [-0,1642; -0,0799]`) | McNemar $b = 43, c = 6$ ($p < 0,0001$)
* **Seed 123:** $\Delta\text{F1} = -0,1046$ (`IC 95%: [-0,1454; -0,0655]`) | McNemar $b = 40, c = 7$ ($p = 1,0 \times 10^{-6}$)
* **Seed 2024:** $\Delta\text{F1} = -0,1678$ (`IC 95%: [-0,2168; -0,1277]`) | McNemar $b = 54, c = 3$ ($p < 0,0001$)

![Painel Comparativo P1 vs P3](results/figures/painel_comparativo_p1_vs_p3.png)
![Grade 4x4 Exemplos](results/figures/grade_4x4_exemplos_p1_p3.png)

---

## 📂 Estrutura Completa do Repositório

```text
Brain-Tumor-Dataset-Seg-Class/
├── README.md                                          # Documentação principal e tabelas consolidadas
├── requirements.txt                                   # Versões exatas do ambiente (PyTorch, timm, transformers)
├── .gitignore                                         # Ignora pesos (.pth), zips pesados e datasets locais
├── data/
│   └── splits.csv                                     # Divisão estratificada única 70/15/15 (2.192 imagens)
├── notebooks/
│   ├── P1_Classificacao_ConvNeXt_Atto.ipynb           # Etapa 1 executada (ConvNeXt-Atto em imagem inteira)
│   ├── P2_Segmentacao_SegFormer.ipynb                 # Etapa 2 executada (SegFormer-B0 em 256x256)
│   └── P3_Classificacao_Guiada_ConvNeXt_Atto.ipynb    # Etapa 3 executada + Auditoria por classe e por imagem
├── results/
│   ├── auditoria_feedback_p3.txt                      # Relatório completo por classe e lista nominal P1 -> P3
│   ├── masks_p2/
│   │   └── mascaras_previstas_teste_p2.zip            # 987 máscaras previstas do teste da Etapa 2 (329 × 3 seeds)
│   ├── spreadsheets/
│   │   ├── P1_classificacao.xlsx                      # Resultados por semente + Média/DP da Etapa 1
│   │   ├── P2_segmentacao.xlsx                        # Resultados Dice/IoU totais e por classe da Etapa 2
│   │   ├── P3_guiada.xlsx                             # Resultados P3 Padrão, Controle GT, Soft-ROI e McNemar
│   │   └── P4_por_imagem.xlsx                         # 987 registros pareados no teste (329 imgs × 3 seeds)
│   └── figures/                                       # Todas as figuras em 300 DPI de P1, P2 e P3 (3 seeds)
└── docs/
    ├── artigo_ieee/
    │   ├── main.tex                                   # Manuscrito IEEE Conference (4 páginas, Overleaf)
    │   └── grade_4x4_exemplos_p1_p3.png               # Figura 2 do artigo (300 DPI)
    ├── reorganizar_drive_colab.py                     # Utilitário de organização da estrutura no Google Drive
    └── notion_template.md                             # Resumo executivo e Lab Log do projeto
```

---

## ▶️ Como Reproduzir no Google Colab

1. **Ambiente:** Abra os notebooks da pasta `notebooks/` no Google Colab com acelerador **GPU NVIDIA T4** e instale as dependências listadas em [`requirements.txt`](requirements.txt).
2. **Estrutura no Google Drive:** Monte o Drive (`/content/drive/MyDrive/Brain_Tumor_Project`) contendo `00_Dataset_e_Splits/DATASET/` (os 2.192 pares imagem/máscara do *Brain Tumor Dataset*) e o arquivo fixo [`data/splits.csv`](data/splits.csv). Os pesos treinados (`.pth`) e pacotes de recortes pesados são mantidos no Drive e ignorados pelo `.gitignore` deste repositório.
3. **Ordem de execução:** Execute sequencialmente `P1_Classificacao_ConvNeXt_Atto.ipynb` → `P2_Segmentacao_SegFormer.ipynb` → `P3_Classificacao_Guiada_ConvNeXt_Atto.ipynb`. Todas as saídas, planilhas (`P1`–`P4`), máscaras previstas do teste (`mascaras_previstas_teste_p2.zip`) e figuras em 300 DPI já estão versionados em `results/`.
