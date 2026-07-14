# Hopfield Continuo para Multiple Instance Learning

Projeto Python/PyTorch para avaliar camadas Hopfield modernas em problemas de Multiple Instance Learning (MIL).

## Organizacao do repositorio

```
src/
├── config.py              # configuracoes globais (compartilhado)
├── mil_data.py            # carregamento e dataloader (compartilhado)
├── metrics.py             # metricas de classificacao (compartilhado)
├── utils.py               # utilitarios gerais (compartilhado)
├── logging_utils.py       # configuracao de logs (compartilhado)
├── models/
│   ├── attention_mil.py                    # AttentionMIL (baseline)
│   ├── hopfield_pooling_mil.py             # HopfieldPoolingMIL
│   ├── mean_pooling_mil.py                 # MeanPoolingMIL
│   └── class_aware_hopfield_pooling_mil.py # ClassAwareHopfieldPoolingMIL
│
├── artigo2/               # Pipeline Artigo 2 + experimentos hiperespectrais
│   ├── download_mil_datasets.py
│   ├── preprocess_miproblems.py
│   ├── validate_processed_datasets.py
│   ├── inspect_mil_file.py
│   ├── train_one_experiment.py
│   ├── run_all_experiments.py
│   ├── analyze_results.py
│   ├── config_hyperspectral.py
│   ├── download_hyperspectral_datasets.py
│   └── preprocess_hyperspectral.py
│
└── artigo3/               # Pipeline Artigo 3 (Class-Aware HopfieldPooling)
    ├── run_artigo3_experiments.py
    ├── analyze_artigo3_results.py
    ├── entropy_analysis.py
    ├── class_aware_analysis.py
    ├── threshold_calibration.py
    ├── statistical_tests.py
    └── generate_final_results.py
```

## Ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/ml-jku/hopfield-layers@f56f929c95b77a070ae675ea4f56b6d54d36e730
```

---

## Artigo 2 — HopfieldPooling vs AttentionMIL (datasets classicos de MIL)

### Datasets

Tiger, Fox, Elephant, MUSK1, MUSK2.
Fonte: https://www.cs.columbia.edu/~andrews/mil/datasets.html

### Fluxo

```bash
python -u src/artigo2/download_mil_datasets.py
python -u src/artigo2/preprocess_miproblems.py --datasets tiger fox elephant musk1 musk2
python -u src/artigo2/validate_processed_datasets.py --datasets tiger fox elephant musk1 musk2

# Treinar um experimento
python -u src/artigo2/train_one_experiment.py \
  --dataset tiger \
  --method hopfield_pooling \
  --hidden-dim 64 \
  --dropout 0.0 \
  --learning-rate 1e-3 \
  --epochs 10 \
  --seed 42

# Rodar todos os experimentos
python -u src/artigo2/run_all_experiments.py \
  --preset main \
  --datasets tiger fox elephant musk1 musk2 \
  --methods hopfield_pooling attention_mil \
  --epochs 80 --seeds 42 7 13

# Analisar resultados
python -u src/artigo2/analyze_results.py
```

---

## Artigo 2 (extensao) — HopfieldPooling em Imagens Hiperespectrais

### Datasets

Indian Pines, Salinas, Pavia University, KSC.
Fonte: Kaggle — sciencelabwork/hyperspectral-image-sensing-dataset-ground-truth

### Fluxo

```bash
# Baixar datasets via Kaggle
pip install kagglehub
python -u src/artigo2/download_hyperspectral_datasets.py

# Verificar arquivos
python -u src/artigo2/download_hyperspectral_datasets.py --check

# Preprocessar (gera um dataset binario por classe)
python -u src/artigo2/preprocess_hyperspectral.py \
  --datasets indian_pines salinas pavia_university ksc

# Rodar experimentos (ex: Indian Pines, classe 2 vs resto)
python -u src/artigo2/run_all_experiments.py \
  --preset main \
  --datasets indian_pines_c02 salinas_c01 pavia_university_c01 ksc_c01 \
  --methods hopfield_pooling attention_mil \
  --epochs 80 --seeds 42 7 13
```

---

## Artigo 3 — Class-Aware HopfieldPooling (KDMiLe 2025)

Usa os mesmos hiperparametros vencedores do Artigo 2 (congelados).
Avalia melhorias incrementais e a extensao Class-Aware.

### Fluxo

```bash
# Rodar todos os experimentos do Artigo 3
python -u src/artigo3/run_artigo3_experiments.py \
  --datasets tiger fox elephant musk1 musk2 \
  --methods attention_mil_original hopfield_pooling_original \
    hopfield_pooling_threshold_calibrated hopfield_pooling_learnable_beta \
    hopfield_pooling_entropy_regularized \
    hopfield_pooling_class_aware_k1 hopfield_pooling_class_aware_k2 hopfield_pooling_class_aware_k4 \
  --seeds 42 7 13 21 33 51 69 87 101 123 \
  --epochs 80 \
  --artigo2-results-dir results \
  --output-dir results_artigo3

# Analisar
python -u src/artigo3/analyze_artigo3_results.py \
  --results-dir results_artigo3 \
  --artigo2-results-dir results \
  --output-dir analysis_outputs_artigo3
```

### Metodos disponiveis (Artigo 3)

- `attention_mil_original` / `attention_mil_threshold_calibrated`
- `hopfield_pooling_original` / `hopfield_pooling_threshold_calibrated`
- `hopfield_pooling_learnable_beta`
- `hopfield_pooling_entropy_regularized`
- `hopfield_pooling_class_aware_k1` / `k2` / `k4`
- `hopfield_pooling_class_aware_k2_margin`
- `hopfield_pooling_class_aware_k2_margin_diversity`

---

## Saidas por experimento

```
results/<method>/<dataset>/<config_id>/
  config.json          final_metrics.json    history.csv
  model_best.pt        model_last.pt         experiment.log
  test_predictions.npz attention_weights.npz
  bag_level_results.csv confusion_matrix.csv
```
