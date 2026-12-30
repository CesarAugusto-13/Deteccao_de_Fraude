# Detecco_de_Fraude

# Detecção de Fraude em Transações de Cartão de Crédito

Notebook em Python (desenvolvido para Google Colab) que carrega a base `creditcard.csv` diretamente via URL, trata o desbalanceamento extremo, treina e compara modelos de classificação, ajusta o limiar de decisão e explica as previsões com SHAP[cite: 1, 2, 3].

## 1. O Problema e Por Que o Desbalanceamento Muda a Avaliação
A base de transações reais de cartão de crédito apresenta um desbalanceamento severo: cerca de **99,8%** das operações são normais (`Class = 0`) e apenas **0,17%** são fraudes (`Class = 1`), com variáveis anonimizadas por PCA (`V1`–`V28`), além de `Time` e `Amount`[cite: 1]. Nesse cenário, a acurácia engana — um modelo trivial que marque tudo como legítimo acerta quase sempre, mas não detecta fraudes[cite: 1]. Por isso, a avaliação prioriza a classe de fraude com:
- **Recall**: proporção de fraudes reais capturadas (reduz perdas financeiras).
- **Precisão**: proporção de alertas de fraude que realmente são fraude (reduz bloqueios indevidos).
- **F1-Score**: média harmónica entre precisão e recall.
- **Curva Precisão-Recall** (junto da curva ROC), mais informativa quando a classe positiva é rara[cite: 1, 2].

## 2. Preparação dos Dados
- **Carregamento direto**: leitura via `pd.read_csv()` a partir do endpoint público do TensorFlow, sem baixar o CSV manualmente[cite: 1].
- **Transformação do valor**: criação de `Amount_log = np.log1p(Amount)` para reduzir a assimetria de valores elevados[cite: 2].
- **Padronização e divisão**: `StandardScaler` aplicado às features e `train_test_split` com `stratify=y` para preservar a proporção de fraudes entre treino e teste[cite: 2].

## 3. Comparação Entre Modelos (Classe Fraude = 1)
Preencha os valores abaixo com os resultados exatos obtidos na sua execução do notebook (mantendo `0.5` como referência e `0.3` como limiar operacional)[cite: 2, 3]:

| Modelo | Limiar | Recall | Precisão | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Regressão Logística (baseline) | 0.5 | _preencher_ | _preencher_ | _preencher_ |
| Random Forest (`class_weight='balanced'`) | 0.5 | _preencher_ | _preencher_ | _preencher_ |
| XGBoost | 0.5 | _preencher_ | _preencher_ | _preencher_ |
| Pipeline ajustado (`GridSearchCV` / `recall`) | 0.3 | _preencher_ | _preencher_ | _preencher_ |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
- **Limiar escolhido (`0.3`)**: baixar o corte de `0.5` para `0.3` aumenta o *recall* (captura mais fraudes), em troca de mais falsos positivos; no relatório, compare ambos os limiares lado a lado[cite: 2, 3].
- **O que o SHAP mostrou**: o *summary plot* evidencia as componentes PCA e o valor transformado com maior peso global na probabilidade de fraude, enquanto o *waterfall plot* detalha quais variáveis puxaram uma transação específica para `1` (fraude) ou `0` (normal)[cite: 1, 2, 3].

## 5. O Que Mudou em Relação à Expert
- **Ajuste de hiperparâmetros e validação**: `GridSearchCV` com `StratifiedKFold` otimizado por `recall` dentro de um `Pipeline` (`StandardScaler` + estimador), evitando vazamento de dados entre dobras[cite: 2, 3].
- **Pesos / balanceamento**: uso explícito de `class_weight='balanced'` no Random Forest e `scale_pos_weight` no XGBoost no *pipeline* principal (com possibilidade de testar reamostragem apenas no treino como experimento separado)[cite: 1, 2, 3].
- **Documentação e reprodutibilidade**: registro explícito da tabela comparativa no limiar `0.3` vs. `0.5` e exemplos de explicação local no notebook[cite: 2, 3].

## Como Executar
1. Abra o notebook no **Google Colab** (ou Jupyter) e execute as células em ordem[cite: 2].
2. Instale `shap` e `xgboost` caso não estejam pré-instalados no ambiente[cite: 2].
