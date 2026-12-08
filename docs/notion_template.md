# 🧠 Classificação Guiada por Segmentação em Ressonância Magnética Cerebral — LIPAI Onboarding (FACOM/UFU)

> **Resumo Executivo & Links Rápidos**
> - 💻 **Repositório GitHub:** [isadantasms/Brain-Tumor-Dataset-Seg-Class](https://github.com/isadantasms/Brain-Tumor-Dataset-Seg-Class)
> - ☁️ **Google Drive (`Brain_Tumor_Project`):** `[Inserir Link do Google Drive]`
> - 📝 **Artigo IEEE (Overleaf — 4 páginas):** `[Inserir Link do Overleaf]`
> - 📊 **Apresentação Final (Slides):** `[Inserir Link dos Slides]`
> - 🔬 **Dataset Oficial:** *Brain Tumor Dataset: Segmentation & Classification* (**2.192 imagens MRI pareadas** | `Glioma: 554`, `Meningioma: 708`, `Pituitary tumor: 930` | Split estratificado fixo `70/15/15` em `splits.csv` | Sementes: `42, 123, 2024`).

### 🎯 Pergunta Central e Hipóteses
* **Pergunta Central:** *A utilização de regiões de interesse (ROIs) identificadas por modelos de segmentação semântica melhora o desempenho de modelos leves de classificação de tumores cerebrais em MRI em comparação com a utilização da imagem completa?*
* **Hipótese Alternativa ($H_1$):** A classificação guiada pela segmentação apresenta desempenho superior à classificação baseada na imagem completa, considerando a **F1-macro** como métrica principal sobre o mesmo conjunto de teste ($N = 329$).
* **Hipótese Nula ($H_0$):** A abordagem guiada pela segmentação **não** apresenta **F1-macro** superior à abordagem baseada na imagem completa.

---

## 📈 Status das Etapas e Métricas Consolidadas (Média ± DP em 3 Seeds: `42, 123, 2024`)

| Etapa | Modelo & Regime | Entrada / Resolução | Parâmetros | Métrica Principal (Teste, $N=329$) | Métricas Complementares (Teste) | Status |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Semana 1 (P1)**<br>Classificação Baseline | `ConvNeXt-Atto`<br>Transfer (ImageNet) | Imagem Completa<br>`224 × 224` | `3,38 M` | **F1-Macro:**<br>`0,9453 ± 0,0096` | **Acc:** `95,03% ± 0,93%`<br>**AUC Macro:** `0,9770 ± 0,0058`<br>**AUC Meningioma:** `0,9658 ± 0,0131` | ✅ Concluída |
| **Semana 2 (P2)**<br>Segmentação Tumoral | `SegFormer-B0`<br>(`nvidia/mit-b0`) | Imagem Completa<br>`256 × 256` | `3,71 M` | **Dice Total:**<br>`0,8165 ± 0,0066` | **IoU Total:** `0,7225 ± 0,0072`<br>**Dice Glioma:** `0,8104 ± 0,0159`<br>**Dice Meningioma:** `0,7584 ± 0,0021`<br>**Dice Pituitary:** `0,8648 ± 0,0083` | ✅ Concluída |
| **Semana 3 (P3)**<br>Classificação Guiada | `SegFormer-B0` →<br>`ConvNeXt-Atto` | ROI Previsto (+15%)<br>`224 × 224` | `3,71 M` + `3,38 M`<br>(`7,09 M` total) | **F1-Macro & $\Delta$F1:**<br>*Atualizar após rodar P3 corrigido* | **IC 95% (Bootstrap 1.000×):** `[..., ...]`<br>**McNemar ($p$-valor):** `p = ...`<br>**Controle GT (F1-Macro):** `... ± ...` | 🔄 Reconstruída (Pronta p/ execução) |
| **Semana 4 (P4)**<br>Artigo & Defesa | Consolidado IEEE +<br>Análise Pareada (`P4`) | — | ≤ 12 M / modelo | Comparação Pareada<br>P1 × P3 × Controle GT | Tabelas 1–3, Fig. 1 (Fluxo), Fig. 2 (Grade 4×4), Discussão de Limitações | 📝 Em Redação |

---

## 🧪 Lab Log — Diário de Engenharia e Decisões Metodológicas

### 📅 Atualização Crítica — Reconstrução Metodológica da Etapa 3 (`P3_Classificacao_Guiada_ConvNeXt_Atto.ipynb`)
Durante a auditoria de reprodutibilidade e alinhamento estrito com o protocolo científico do LIPAI, identificamos e corrigimos quatro pontos estruturais na versão preliminar da Etapa 3:

1. **Eliminação do *Domain Shift* entre Treino e Inferência (Migração Treino GT $\rightarrow$ ROIs Previstos):**
   * *Problema anterior:* O classificador da P3 estava sendo treinado em recortes extraídos das máscaras reais (*Ground Truth*) e avaliado na validação/teste em recortes extraídos das máscaras previstas pelo SegFormer, introduzindo mudança de distribuição (*train-test mismatch*).
   * *Correção aplicada:* Agora os recortes de **treino, validação e teste** são gerados de forma homogênea a partir das **máscaras previstas** pelo `SegFormer-B0` da respectiva semente (regra fixa: *bounding box* envolvendo todos os componentes conexos + `15%` de margem limitada às bordas $\rightarrow 224 \times 224$, com *fallback* para imagem completa e contagem explícita em `n_recortes_vazios_teste`).
2. **Inclusão do Experimento de Controle com Máscara Real (GT) no Teste:**
   * *Motivação científica:* Para separar quanto da diferença de desempenho ($\Delta$ F1-macro entre P3 e P1) se deve a **erros/imprecisões da segmentação** versus **perda de contexto anatômico global** (ex.: referência espacial da sela túrcica e meninges), adicionamos a avaliação controlada do classificador P3 sobre recortes de teste gerados pela máscara real (`Controle_Mascara_Real_GT`).
3. **Pareamento Estrito de Checkpoints por Semente (`42, 123, 2024`):**
   * *Problema anterior:* Todas as sementes da P3 carregavam um único arquivo genérico `best_segformer_b0.pth` e `drop_path_rate` padrão (`0.0`).
   * *Correção aplicada:* Cada execução $s \in \{42, 123, 2024\}$ agora carrega exclusivamente `best_segformer_b0_seed{s}.pth` (P2) e compara suas predições de forma 100% pareada contra `best_convnext_atto_seed{s}.pth` (P1), mantendo `drop_path_rate=0.2`, `AdamW` (`lr_backbone=1e-4`, `lr_head=1e-3`, `weight_decay=1e-2`), mesmos pesos de classe do treino e *Early Stopping* (`paciência=10`) na validação.
4. **Rastreabilidade Estatística por Imagem (`P4_por_imagem.xlsx`) e Mitigação de I/O no Drive:**
   * Implementado *bootstrap* pareado de `1.000` reamostragens para o IC 95% de $\Delta$ F1-macro e teste exato/qui-quadrado de McNemar ($\alpha = 0,05$).
   * Gerada automaticamente a planilha `P4_por_imagem.xlsx` cruzando mudanças de decisão (`acerto → erro` e `erro → acerto`) com o `Dice` e `IoU` individuais de cada imagem de teste.
   * Recortes compactados por semente em pacotes `.zip` (`recortes_roi_seed{seed}.zip`), eliminando gargalos de leitura/escrita de pequenos arquivos no Google Drive.

---

## ✅ Checklist Final — Semana 4 (Artigo IEEE + Apresentação + Repositório)

### 📄 Artigo Científico (Modelo IEEE Conference — Máximo 4 Páginas incluindo Referências)
- [ ] **Título, Autores, Resumo (150–200 palavras) e Palavras-chave (~0,3 pág.):** estruturar o resumo nas 4 frases obrigatórias (contexto/problema $\rightarrow$ método comparativo no Brain Tumor MRI $\rightarrow$ F1-macro P3 vs. P1 e $p$-valor de McNemar $\rightarrow$ resposta direta à pergunta central).
- [ ] **1. Introdução (~0,6 pág.):** relevância clínica da diferenciação entre *Glioma*, *Meningioma* e *Pituitary tumor*; lacuna sobre viés de fundo vs. perda de contexto anatômico; enunciado formal de $H_1$ e $H_0$ + 3 contribuições.
- [ ] **2. Metodologia (~1,0 pág.):** descrição das 2.192 imagens pareadas, split único `70/15/15` (`splits.csv`), pré-processamento e pesos por classe no treino, configurações de `ConvNeXt-Atto` (`3,38 M`) e `SegFormer-B0` (`3,71 M`), regra de recorte (+15% de margem + fallback) e **Figura 1** (diagrama comparativo Baseline vs. Guiada).
- [ ] **3. Resultados e Discussão (~1,4 pág.):**
  - [ ] **Tabela 1:** Classificação em imagem inteira (P1 — Média ± DP nas 3 seeds).
  - [ ] **Tabela 2:** Segmentação semântica (P2 — Dice e IoU total e por classe nas 3 seeds).
  - [ ] **Tabela 3:** Comparação principal P1 × P3 (ROI previsto e Controle GT), destacando $\Delta$ F1-macro, IC 95% (*bootstrap* 1.000×) e $p$-valor de McNemar.
  - [ ] **Figura 2 (Grade 4×4 em 300 DPI):** 2 acertos + 2 erros (incluindo `erro → acerto` e `acerto → erro`), mostrando MRI original, máscara GT, máscara prevista e predições P1/P3.
  - [ ] **Subseção de Limitações Obrigatórias:** ausência de metadados de paciente/exame no dataset público (potencial correlação entre fatias), ausência de validação externa multicêntrica, perda de referências anatômicas globais no recorte fechado (sela túrcica/meninges) e dependência da qualidade da borda segmentada.
- [ ] **4. Conclusão (~0,3 pág.) & Referências IEEE (~0,4 pág.):** resposta objetiva à pergunta central sustentada pelos números, melhor regime identificado, trabalho futuro concreto (ex.: arquitetura *dual-stream* combinando imagem global + ROI ou canal de atenção espacial) e 8–12 referências em formato IEEE + link público do GitHub.

### 🎤 Apresentação Oral (10 min exposição + 5 min arguição — Até 8 Slides)
- [ ] **Slide 1 — Problema Clínico e Hipótese:** diferenciação de tumores cerebrais em MRI, pergunta central e hipóteses $H_1 / H_0$.
- [ ] **Slide 2 — Dataset e Protocolo Experimental:** 2.192 pares MRI/máscara, split fixo `70/15/15`, controle contra vazamento e 3 sementes (`42, 123, 2024`).
- [ ] **Slide 3 — Etapa 1 (Baseline `ConvNeXt-Atto`):** arquitetura (`3,38 M`), F1-macro `0,9453 ± 0,0096` e matrizes de confusão.
- [ ] **Slide 4 — Etapa 2 (Segmentação `SegFormer-B0`):** arquitetura (`3,71 M`), Dice `0,8165 ± 0,0066` e painel de sobreposições (VP/FP/FN).
- [ ] **Slides 5 e 6 — Etapa 3 (Guiada) & Tabela Comparativa:** regra de recorte (+15%), comparação P1 × P3 Previsto × Controle GT, Forest Plot do IC 95% (*bootstrap*) e teste de McNemar.
- [ ] **Slide 7 — Análise Visual de Casos (Grade 4×4):** relação entre `Dice`, contexto anatômico e transições `erro → acerto` / `acerto → erro`.
- [ ] **Slide 8 — Conclusão, Limitações e Trabalhos Futuros:** limitações do estudo e **frase final respondendo diretamente à pergunta central**.
