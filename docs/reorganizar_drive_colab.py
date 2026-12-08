"""
Script de Reorganização Automática do Google Drive — Brain_Tumor_Project
Executar em uma célula do Google Colab com o Google Drive montado.
"""

import os
import re
import shutil
import hashlib
import pandas as pd
from pathlib import Path

# Se estiver no Colab, garante que o Drive esteja montado
try:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
except ImportError:
    pass

ROOT = Path(os.environ.get('BT_PROJECT_DIR', '/content/drive/MyDrive/Brain_Tumor_Project'))
if not ROOT.is_dir():
    raise FileNotFoundError(f'Pasta do projeto não encontrada: {ROOT}')

# MODO_SIMULACAO = False executa a reorganização real; mude para True se quiser apenas pré-visualizar
MODO_SIMULACAO = False

# 1. Criação da árvore limpa e padronizada
ESTRUTURA = {
    '00_ds':        ROOT / '00_Dataset_e_Splits',
    '01_p1':        ROOT / '01_Etapa1_Classificacao',
    '01_p1_fig':    ROOT / '01_Etapa1_Classificacao' / 'figuras',
    '01_p1_ckpt':   ROOT / '01_Etapa1_Classificacao' / 'checkpoints',
    '02_p2':        ROOT / '02_Etapa2_Segmentacao',
    '02_p2_fig':    ROOT / '02_Etapa2_Segmentacao' / 'figuras',
    '02_p2_ckpt':   ROOT / '02_Etapa2_Segmentacao' / 'checkpoints',
    '03_p3':        ROOT / '03_Etapa3_Guiada',
    '03_p3_fig':    ROOT / '03_Etapa3_Guiada' / 'figuras',
    '03_p3_roi':    ROOT / '03_Etapa3_Guiada' / 'recortes_roi',
    '03_p3_ckpt':   ROOT / '03_Etapa3_Guiada' / 'checkpoints',
    '04_art':       ROOT / '04_Artigo_e_Apresentacao',
    'backup_dup':   ROOT / '_arquivados_duplicatas_antigas',
}

if not MODO_SIMULACAO:
    for pasta in ESTRUTURA.values():
        pasta.mkdir(parents=True, exist_ok=True)

log_acoes = []

def sha256_arquivo(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()

def mover_seguro(origem: Path, destino: Path):
    """
    Move `origem` para `destino` sem perda de dados:
    - Se `origem == destino`, ignora.
    - Se `destino` já existe:
        * Se forem idênticos (mesmo SHA-256) ou `destino` for mais recente, move `origem` para `_arquivados_duplicatas_antigas/`.
        * Se `origem` for mais recente que `destino`, arquiva `destino` antigo e promove `origem`.
    """
    origem = origem.resolve()
    destino_abs = destino.resolve() if destino.exists() else destino
    if str(origem) == str(destino_abs):
        return

    if destino.exists():
        if origem.is_file() and destino.is_file():
            mesmo_hash = (origem.stat().st_size == destino.stat().st_size) and (sha256_arquivo(origem) == sha256_arquivo(destino))
            if mesmo_hash or origem.stat().st_mtime <= destino.stat().st_mtime:
                arq_dup = ESTRUTURA['backup_dup'] / f'{origem.stem}__dup_{int(origem.stat().st_mtime)}{origem.suffix}'
                log_acoes.append(f'[DUPLICATA ARQUIVADA] {origem.relative_to(ROOT)} -> {arq_dup.relative_to(ROOT)}')
                if not MODO_SIMULACAO:
                    shutil.move(str(origem), str(arq_dup))
                return
            else:
                arq_old = ESTRUTURA['backup_dup'] / f'{destino.stem}__old_{int(destino.stat().st_mtime)}{destino.suffix}'
                log_acoes.append(f'[VERSÃO ANTIGA ARQUIVADA] {destino.relative_to(ROOT)} -> {arq_old.relative_to(ROOT)}')
                if not MODO_SIMULACAO:
                    shutil.move(str(destino), str(arq_old))

    log_acoes.append(f'[MOVIDO] {origem.relative_to(ROOT)} -> {destino.relative_to(ROOT)}')
    if not MODO_SIMULACAO:
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(origem), str(destino))

# 2. Move a pasta DATASET/ intacta para 00_Dataset_e_Splits/DATASET
pasta_dataset_antiga = ROOT / 'DATASET'
pasta_dataset_nova = ESTRUTURA['00_ds'] / 'DATASET'
if pasta_dataset_antiga.is_dir() and not pasta_dataset_nova.exists():
    log_acoes.append(f'[DATASET MOVIDO] DATASET/ -> 00_Dataset_e_Splits/DATASET/')
    if not MODO_SIMULACAO:
        shutil.move(str(pasta_dataset_antiga), str(pasta_dataset_nova))

# 3. Consolida um único splits.csv oficial (70/15/15 das 2.192 imagens) em 00_Dataset_e_Splits/splits.csv
candidatos_splits = [
    ESTRUTURA['00_ds'] / 'splits.csv',
    ROOT / 'splits_segformer.csv',
    ROOT / 'splits.csv',
    ROOT / 'splits_p1_2192.csv',
]
split_escolhido = None
for cand in candidatos_splits:
    if cand.is_file():
        try:
            df_s = pd.read_csv(cand)
            if len(df_s) == 2192:
                split_escolhido = cand
                break
        except Exception:
            pass

destino_split_unico = ESTRUTURA['00_ds'] / 'splits.csv'
if split_escolhido is not None:
    df_sp = pd.read_csv(split_escolhido)
    # Garante presença simultânea das colunas canônicas (arquivo, classe, particao) e de compatibilidade (id, rel_img, rel_mask, split)
    cols_low = {c.lower(): c for c in df_sp.columns}
    col_arq = cols_low.get('arquivo') or cols_low.get('rel_img') or cols_low.get('rel_path')
    col_cls = cols_low.get('classe') or cols_low.get('label')
    col_prt = cols_low.get('particao') or cols_low.get('split')

    df_canon = pd.DataFrame()
    df_canon['arquivo']  = df_sp[col_arq].astype(str)
    df_canon['classe']   = df_sp[col_cls].astype(str)
    df_canon['particao'] = df_sp[col_prt].astype(str).str.strip().str.lower()
    df_canon['id']       = df_canon.apply(lambda r: f"{r['classe']}_{Path(r['arquivo']).stem}".replace(' ', '_'), axis=1)
    df_canon['rel_img']  = df_canon['arquivo']
    df_canon['rel_mask'] = df_canon['arquivo'].apply(lambda p: f"{Path(p).parent.name}/{Path(p).stem}_mask{Path(p).suffix}")
    df_canon['split']    = df_canon['particao']

    if not MODO_SIMULACAO:
        df_canon.to_csv(destino_split_unico, index=False)
    log_acoes.append(f'[SPLIT ÚNICO CONSOLIDADO] {split_escolhido.name} (2.192 linhas) -> 00_Dataset_e_Splits/splits.csv')

# Arquiva CSVs de splits antigos/POC (ex.: splits_segformer_poc100.csv, splits_p1_2192.csv duplicado)
for csv_extra in list(ROOT.glob('splits*.csv')):
    if csv_extra.is_file():
        arq_csv = ESTRUTURA['backup_dup'] / csv_extra.name
        log_acoes.append(f'[SPLIT ANTIGO ARQUIVADO] {csv_extra.name} -> _arquivados_duplicatas_antigas/{csv_extra.name}')
        if not MODO_SIMULACAO:
            shutil.move(str(csv_extra), str(arq_csv))

# 4. Classificação e roteamento automático dos arquivos soltos e subpastas legadas (Entregaveis_P2, recortes_roi, etc.)
PASTAS_PROTEGIDAS = {p.name for p in ESTRUTURA.values()} | {'DATASET'}

def classificar_destino(arq: Path):
    nome = arq.name
    low = nome.lower()
    suf = arq.suffix.lower()

    # Ignora arquivos POC obsoletos de 4 classes / 100 imagens -> move para arquivados
    if any(tag in low for tag in ['poc100', 'full_img']):
        return ESTRUTURA['backup_dup'] / nome

    # --- Checkpoints (.pth) ---
    if suf == '.pth':
        if 'segformer' in low:
            # Checkpoint legado sem semente no nome vai para arquivo morto
            if not re.search(r'seed(42|123|2024)', low):
                return ESTRUTURA['backup_dup'] / nome
            return ESTRUTURA['02_p2_ckpt'] / nome
        if 'p3' in low or 'guiada' in low or 'roi' in low:
            return ESTRUTURA['03_p3_ckpt'] / nome
        if 'convnext' in low:
            if not re.search(r'seed(42|123|2024)', low):
                return ESTRUTURA['backup_dup'] / nome
            return ESTRUTURA['01_p1_ckpt'] / nome

    # --- Planilhas (.xlsx) ---
    if suf == '.xlsx':
        if low.startswith('p1_classificacao'):
            return ESTRUTURA['01_p1'] / 'P1_classificacao.xlsx'
        if low in ('p2_segmentacao.xlsx', 'p2_segmentacao_segformer.xlsx'):
            # Mantém P2_segmentacao.xlsx oficial; arquiva cópia redundante
            return ESTRUTURA['02_p2'] / 'P2_segmentacao.xlsx'
        if low.startswith('p3_guiada'):
            return ESTRUTURA['03_p3'] / 'P3_guiada.xlsx'
        if low.startswith('p4_por_imagem'):
            return ESTRUTURA['03_p3'] / 'P4_por_imagem.xlsx'

    # --- Compactados (.zip) ---
    if suf == '.zip':
        if 'mascaras_previstas_teste_p2' in low or 'predicoes_teste_segformer' in low:
            return ESTRUTURA['02_p2'] / 'mascaras_previstas_teste_p2.zip'
        if 'roi' in low or re.search(r'seed(42|123|2024)', low):
            return ESTRUTURA['03_p3_roi'] / nome

    # --- Figuras (.png, .jpg, .pdf) ---
    if suf in ('.png', '.jpg', '.jpeg'):
        if any(k in low for k in ['p3', 'roi', 'comparacao_p1_vs_p3', 'grade_4x4']):
            return ESTRUTURA['03_p3_fig'] / nome
        if any(k in low for k in ['segformer', 'sobreposicoes', 'piores_casos', 'p2', 'comparativo_3seeds_teste']):
            return ESTRUTURA['02_p2_fig'] / nome
        if any(k in low for k in ['p1', 'matriz_confusao', 'matrizes_confusao', 'curvas_aprendizado', 'amostras']):
            return ESTRUTURA['01_p1_fig'] / nome

    # --- Artigos, PDFs e Apresentações ---
    if suf in ('.pdf', '.pptx', '.tex', '.bib', '.docx'):
        return ESTRUTURA['04_art'] / nome

    return None

# Varre arquivos na raiz e nas pastas legadas (Entregaveis_P2, Entregaveis_P1, P3)
origens_para_varrer = [ROOT]
for legada in ['Entregaveis_P1', 'Entregaveis_P2', 'P3']:
    p_leg = ROOT / legada
    if p_leg.is_dir():
        origens_para_varrer.append(p_leg)

for pasta_varrer in origens_para_varrer:
    for item in sorted(pasta_varrer.iterdir()):
        if pasta_varrer == ROOT and item.name in PASTAS_PROTEGIDAS:
            continue
        if item.is_file():
            dest = classificar_destino(item)
            if dest is not None:
                mover_seguro(item, dest)

# Se existir pasta solta de máscaras previstas de P2 sem zip, compacta em mascaras_previstas_teste_p2.zip
for pasta_masks_legada in [
    ROOT / 'Entregaveis_P2' / 'predicoes_teste_segformer',
    ROOT / 'predicoes_teste_segformer',
]:
    if pasta_masks_legada.is_dir():
        zip_masks_dest = ESTRUTURA['02_p2'] / 'mascaras_previstas_teste_p2.zip'
        if not zip_masks_dest.is_file() and not MODO_SIMULACAO:
            shutil.make_archive(str(zip_masks_dest.with_suffix('')), 'zip', root_dir=pasta_masks_legada)
            log_acoes.append(f'[ZIP CRIADO] {pasta_masks_legada.relative_to(ROOT)} -> 02_Etapa2_Segmentacao/mascaras_previstas_teste_p2.zip')
        if not MODO_SIMULACAO:
            shutil.move(str(pasta_masks_legada), str(ESTRUTURA['backup_dup'] / f'{pasta_masks_legada.name}_dir'))

# Se existir pasta solta recortes_roi na raiz, compacta cada subpasta em .zip dentro de 03_Etapa3_Guiada/recortes_roi/
pasta_rois_antiga = ROOT / 'recortes_roi'
if pasta_rois_antiga.is_dir():
    for sub in sorted(pasta_rois_antiga.iterdir()):
        if sub.is_dir():
            z_out = ESTRUTURA['03_p3_roi'] / f'recortes_legado_{sub.name}.zip'
            if not z_out.is_file() and not MODO_SIMULACAO:
                shutil.make_archive(str(z_out.with_suffix('')), 'zip', root_dir=sub)
                log_acoes.append(f'[ROI COMPACTADO] recortes_roi/{sub.name} -> {z_out.relative_to(ROOT)}')
        elif sub.is_file() and sub.suffix.lower() == '.zip':
            mover_seguro(sub, ESTRUTURA['03_p3_roi'] / sub.name)
    if not MODO_SIMULACAO:
        shutil.move(str(pasta_rois_antiga), str(ESTRUTURA['backup_dup'] / 'recortes_roi_antigo_descompactado'))

# Remove pastas legadas caso tenham ficado vazias
if not MODO_SIMULACAO:
    for legada in ['Entregaveis_P1', 'Entregaveis_P2', 'P3']:
        p_leg = ROOT / legada
        if p_leg.is_dir() and not any(p_leg.iterdir()):
            p_leg.rmdir()

print('=' * 85)
print(f'REORGANIZAÇÃO CONCLUÍDA (MODO_SIMULACAO={MODO_SIMULACAO}) — Total de ações: {len(log_acoes)}')
print('=' * 85)
for acao in log_acoes:
    print(' ', acao)

print('\n=== ÁRVORE ATUALIZADA EM Brain_Tumor_Project ===')
for chave in ['00_ds', '01_p1', '02_p2', '03_p3', '04_art']:
    base = ESTRUTURA[chave]
    if base.is_dir():
        n_arqs = sum(1 for _ in base.rglob('*') if _.is_file())
        print(f'📁 {base.name}/ ({n_arqs} arquivos)')
        for sub in sorted(base.iterdir()):
            if sub.name == 'DATASET':
                print('   └── 📂 DATASET/ (preservado intacto)')
            elif sub.is_dir():
                c_sub = sum(1 for _ in sub.rglob('*') if _.is_file())
                print(f'   ├── 📂 {sub.name}/ ({c_sub} arquivos)')
            else:
                print(f'   ├── 📄 {sub.name}')
