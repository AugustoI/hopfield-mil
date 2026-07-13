# Hopfield Continuo para Multiple Instance Learning

Projeto Python/PyTorch para avaliar camadas Hopfield modernas com estados continuos em benchmarks classicos de Multiple Instance Learning (MIL), comparando `HopfieldPooling` com Attention-Based MIL.

## Datasets reais usados

Este projeto usa somente os datasets reais da pagina classica de MIL da Columbia:

- Tiger
- Fox
- Elephant
- MUSK1
- MUSK2

Fonte: https://www.cs.columbia.edu/~andrews/mil/datasets.html

Os scripts usam exclusivamente arquivos reais baixados da Columbia. Se os arquivos reais faltarem, os scripts falham com mensagem clara.

## Ambiente local no servidor

Crie e ative um ambiente virtual local para evitar problemas de permissao:

```bash
cd "/home/gustavo_augusto/projects/artigo 2"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install git+https://github.com/ml-jku/hopfield-layers@f56f929c95b77a070ae675ea4f56b6d54d36e730
```

Se `hopfield-layers` nao estiver instalado, o metodo `hopfield_pooling` falhara com uma mensagem indicando o comando acima.

## Fluxo principal

Execute nesta ordem:

```bash
cd "/home/gustavo_augusto/projects/artigo 2"
source .venv/bin/activate

python -u src/download_mil_datasets.py
python -u src/preprocess_miproblems.py --datasets tiger fox elephant musk1 musk2
python -u src/validate_processed_datasets.py --datasets tiger fox elephant musk1 musk2

python -u src/train_one_experiment.py \
  --dataset tiger \
  --method hopfield_pooling \
  --hidden-dim 64 \
  --dropout 0.0 \
  --learning-rate 1e-3 \
  --epochs 10 \
  --seed 42
```

Baseline AttentionMIL:

```bash
python -u src/train_one_experiment.py \
  --dataset tiger \
  --method attention_mil \
  --hidden-dim 64 \
  --dropout 0.0 \
  --learning-rate 1e-3 \
  --epochs 10 \
  --seed 42
```

## Organizacao dos dados

O downloader cria:

```text
data/raw/downloads/
data/raw/columbia/
data/raw/tiger/
data/raw/fox/
data/raw/elephant/
data/raw/musk1/
data/raw/musk2/
```

Cada dataset processado gera:

```text
data/processed/<dataset>/X.npy
data/processed/<dataset>/bag_ids.npy
data/processed/<dataset>/bag_labels.npy
data/processed/<dataset>/splits.json
data/processed/<dataset>/metadata.json
```

O preprocessamento le os `.mat` da Columbia com variaveis `bag_ids`, `features` e `labels`, converte labels `-1/+1` para `0/1`, remapeia bags para indices consecutivos e divide treino/validacao/teste por bag.

Para inspecionar manualmente um `.mat`:

```bash
python -u src/inspect_mil_file.py --path data/raw/tiger/tiger_100x100_matlab.mat
```

## Rodar todos os experimentos

Teste rapido:

```bash
python -u src/run_all_experiments.py \
  --preset quick \
  --datasets tiger fox elephant musk1 musk2 \
  --methods hopfield_pooling attention_mil \
  --epochs 5 \
  --seeds 42
```

Execucao geral em background:

```bash
mkdir -p logs

LOG="logs/artigo2_$(date +%Y%m%d_%H%M%S).log"

nohup bash -lc "cd '/home/gustavo_augusto/projects/artigo 2' && source .venv/bin/activate && python -u src/run_all_experiments.py --preset main --datasets tiger fox elephant musk1 musk2 --methods hopfield_pooling attention_mil --epochs 80 --seeds 42 7 13" > "$LOG" 2>&1 &

echo $! > logs/pid_artigo2.txt
```

Acompanhar:

```bash
tail -f logs/artigo2_*.log
```

Ver se esta rodando:

```bash
ps -p $(cat logs/pid_artigo2.txt)
```

Parar:

```bash
kill $(cat logs/pid_artigo2.txt)
```

## Saidas por experimento

```text
results/<method>/<dataset>/<config_id>/
  config.json
  history.csv
  final_metrics.json
  test_predictions.npz
  attention_weights.npz
  confusion_matrix.csv
  classification_report.csv
  bag_level_results.csv
  model_best.pt
  model_last.pt
  experiment.log
```

## Analise de resultados

```bash
python -u src/analyze_results.py
```

Tabelas ficam em `analysis_outputs/tables/`:

- `dataset_characterization.csv`
- `best_results_by_dataset_method.csv`
- `comparison_hopfield_vs_attention.csv`
- `hopfield_best_hyperparameters.csv`

Figuras ficam em `analysis_outputs/figures/`, incluindo curvas de validacao, distribuicoes de atencao, comparacoes globais e ablations Hopfield.

## Cuidados metodologicos

- A melhor configuracao e selecionada por validacao, nunca por teste.
- O teste e avaliado apenas depois de recarregar `model_best.pt`.
- Splits sao feitos por bag, nao por instancia.
- A normalizacao das features usa somente instancias de treino.
- Seeds, metadados e configuracoes sao salvos junto dos resultados.
- `attention_weights.npz` e `bag_level_results.csv` registram informacoes de interpretabilidade quando o metodo fornece pesos.

## Experimentos do Artigo 3

O pipeline do Artigo 3 e separado do Artigo 2. Ele reutiliza o mesmo split fixo e congela, por dataset e familia de modelo, os hiperparametros da configuracao vencedora registrada em `analysis_outputs/tables/best_results_by_dataset_method.csv`. As novas seeds alteram inicializacao e ordem dos minibatches, mas nao o conjunto de teste.

Variantes disponiveis:

- `attention_mil_original`: limiar 0.5;
- `attention_mil_threshold_calibrated`: mesmo modelo e mesmas probabilidades do original, com limiar escolhido na validacao;
- `hopfield_pooling_original`: beta 1.0, um update, limiar 0.5 e sem entropia;
- `hopfield_pooling_threshold_calibrated`: mesmo modelo Hopfield original, com limiar calibrado;
- `hopfield_pooling_learnable_beta`: beta global positivo aprendido a partir de 1.0;
- `hopfield_pooling_entropy_regularized`: grade de lambda com beta 1.0 e limiar 0.5.

Em `entropy_mode=minimize`, o objetivo e `BCE + lambda * H` e favorece associacoes concentradas. O modo opcional `maximize` usa `BCE - lambda * H` e favorece associacoes distribuidas.

Execucao completa:

```bash
python -u src/run_artigo3_experiments.py \
  --datasets tiger fox elephant musk1 musk2 \
  --methods attention_mil_original attention_mil_threshold_calibrated hopfield_pooling_original hopfield_pooling_threshold_calibrated hopfield_pooling_learnable_beta hopfield_pooling_entropy_regularized \
  --seeds 42 7 13 21 33 51 69 87 101 123 \
  --epochs 80 \
  --output-dir results_artigo3
```

Use `--resume` para ignorar configuracoes que ja tenham `final_metrics.json`. Por padrao, a regularizacao executa `--entropy-modes minimize --entropy-lambdas 1e-4 1e-3 1e-2`. Logs gerais e falhas ficam em `logs_artigo3/`.

Analise:

```bash
python -u src/analyze_artigo3_results.py \
  --results-dir results_artigo3 \
  --artigo2-results-dir results \
  --output-dir analysis_outputs_artigo3
```

As tabelas sao gravadas em `analysis_outputs_artigo3/tables/` e as oito figuras principais em `analysis_outputs_artigo3/figures/`. O Wilcoxon e bilateral, pareado por seed em cada dataset e por `dataset + seed` no agregado. Para a comparacao principal de entropia, o lambda e selecionado por AUC media de validacao, com desempate por loss de validacao e menor lambda.

Smoke test:

```bash
python -u src/run_artigo3_experiments.py \
  --datasets tiger \
  --methods attention_mil_original hopfield_pooling_original hopfield_pooling_learnable_beta hopfield_pooling_entropy_regularized \
  --seeds 42 7 \
  --epochs 2 \
  --output-dir results_artigo3_smoke_test

python -u src/analyze_artigo3_results.py \
  --results-dir results_artigo3_smoke_test \
  --artigo2-results-dir results \
  --output-dir analysis_outputs_artigo3_smoke_test
```

Os artefatos novos ficam apenas em `results_artigo3*`, `analysis_outputs_artigo3*` e `logs_artigo3/`; os CSVs e resultados do Artigo 2 nao sao sobrescritos.

## Class-Aware HopfieldPooling

A extensao Class-Aware testa se consultas associadas as classes recuperam evidencias mais especificas que a consulta generica da HopfieldPooling original. O encoder permanece compartilhado; a camada Hopfield usa `K` consultas positivas e `K` negativas, beta fixo em 1.0 e uma atualizacao. As representacoes de cada classe sao a media dos seus K prototipos.

No modo padrao, dois heads independentes produzem `s_pos` e `s_neg`, e o logit binario e `s_pos - s_neg`. O modo customizado `concat` classifica `concat(z_pos, z_neg, z_pos-z_neg)`, mas continua registrando os dois scores e o evidence gap.

Metodos predefinidos:

- `hopfield_pooling_class_aware_k1`, `k2` e `k4`: K=1, 2 e 4, sem perdas auxiliares;
- `hopfield_pooling_class_aware_k2_margin`: margem 1.0 com peso 0.1;
- `hopfield_pooling_class_aware_k2_margin_diversity`: margem 0.1 e diversidade 0.01;
- variantes `k1`, `k2` e `k4` com sufixo `_threshold_calibrated`: reutilizam o treinamento-base;
- `hopfield_pooling_class_aware_custom`: configurado pelas flags `--class-aware-*`.

Execucao completa dos cinco presets:

```bash
python -u src/run_artigo3_experiments.py \
  --datasets tiger fox elephant musk1 musk2 \
  --methods hopfield_pooling_class_aware_k1 hopfield_pooling_class_aware_k2 hopfield_pooling_class_aware_k4 hopfield_pooling_class_aware_k2_margin hopfield_pooling_class_aware_k2_margin_diversity \
  --seeds 42 7 13 21 33 51 69 87 101 123 \
  --epochs 80 \
  --artigo2-results-dir results \
  --output-dir results_artigo3 \
  --logs-dir logs_artigo3 \
  --device auto \
  --resume
```

Exemplo customizado:

```bash
python -u src/run_artigo3_experiments.py \
  --datasets tiger \
  --methods hopfield_pooling_class_aware_custom \
  --seeds 42 \
  --epochs 80 \
  --class-aware-num-queries 2 \
  --class-aware-classifier-mode concat \
  --class-aware-use-margin-loss \
  --class-aware-use-diversity-loss \
  --class-aware-margin-lambda 0.1 \
  --class-aware-diversity-lambda 0.01 \
  --class-aware-margin-value 1.0 \
  --output-dir results_artigo3
```

As flags customizadas nao alteram os presets nomeados. Toda configuracao entra no run ID, e `--resume` nunca sobrescreve uma execucao completa.

Smoke test Class-Aware:

```bash
python -u src/run_artigo3_experiments.py \
  --datasets tiger \
  --methods hopfield_pooling_original hopfield_pooling_class_aware_k1 hopfield_pooling_class_aware_k2 \
  --seeds 42 7 \
  --epochs 2 \
  --artigo2-results-dir results \
  --output-dir results_artigo3_classaware_smoke_test \
  --logs-dir logs_artigo3 \
  --device auto

python -u src/analyze_artigo3_results.py \
  --results-dir results_artigo3_classaware_smoke_test \
  --artigo2-results-dir results \
  --output-dir analysis_outputs_artigo3_classaware_smoke_test
```

Interpretacao das metricas:

- `evidence_gap = s_pos - s_neg`: deve ser maior em bags positivas e menor em negativas;
- overlap positivo/negativo: soma dos minimos entre as duas distribuicoes medias; valores altos indicam foco nas mesmas instancias;
- entropia: mede a dispersao da atencao de cada classe;
- `k90`: quantidade de instancias que acumula 90% da massa de atencao;
- cossenos intra-classe: medem colapso entre consultas da mesma classe;
- cosseno positivo-negativo: mede semelhanca entre os dois grupos de consultas.

As tabelas `class_aware_*.csv` e as oito figuras `class_aware_*.png` sao geradas pelo analisador principal. Atenções por bag ficam em `class_aware_attention_weights.npz`, e as consultas finais em `class_queries.npz`.
