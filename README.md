# 🔋 SolarStorage LFP-Health API — RESTful Backend & Embedded ML Service

API RESTful desenvolvida em **Python 3** com **Flask-OpenAPI3**, **SQLAlchemy**, **Pydantic** e **Scikit-Learn** para diagnóstico preditivo do Estado de Saúde (*State of Health* — $\text{SoH}$) e risco operacional de **Bancos de Baterias de Fosfato de Ferro-Lítio ($\text{LiFePO}_4$ / LFP)** no ecossistema **SolarStorage**.

Diferente de químicas baseadas em óxidos metálicos (como NMC ou LCO), a curva de tensão de circuito aberto ($\text{OCV}$) das células LFP apresenta um **platô extremamente plano** entre $20\%$ e $80\%$ do Estado de Carga ($\text{SoC}$), mantendo-se praticamente constante entre $3,20\text{ V}$ e $3,35\text{ V}$ por célula. Por esse motivo, o serviço utiliza um *pipeline* de **Machine Learning supervisionado** embarcado para classificar a saúde do banco a partir de $6$ indicadores físicos acumulados pelo Sistema de Gerenciamento de Baterias (BMS), persistindo cada diagnóstico em banco relacional para auditoria.

* **Repositório Front-End (Interface Web):** [`solarstorage-lfp-frontend`](https://github.com/lorragcc/solarstorage-lfp-frontend)

---

## 🚀 Tecnologias Utilizadas

- **Python 3.10+**
- **Flask 3.0+ & Flask-OpenAPI3** — Framework web micro com geração automática de documentação Swagger/RapiDoc.
- **Scikit-Learn 1.5+** — *Pipeline* de classificação embarcado (`SimpleImputer`, `StandardScaler`/`MinMaxScaler` e estimador otimizado).
- **SQLAlchemy 2.0+** — ORM relacional para persistência do histórico de diagnósticos em **SQLite 3**.
- **Pydantic 2.0+** — Validação rigorosa de contratos DTO e limites físicos dos sensores BMS.
- **Flask-CORS** — Habilitação de requisições *Cross-Origin* para integração com o front-end.
- **PyTest & Flake8** — Auditoria automatizada de métricas do modelo (*Quality Gate*), testes funcionais caixa-preta e análise estática PEP-8.

---

## 🏛️ Arquitetura do Projeto & Estrutura de Arquivos

O serviço combina o padrão **MVC (Model-View-Controller)** com uma camada dedicada de **Machine Learning (`ml/`)** aderente aos princípios **SOLID** (Responsabilidade Única, Inversão de Dependência e padrão *Singleton* para carregamento do artefato `.pkl`):

```text
solarstorage-lfp-backend/
├── artifacts/                # Artefatos binários e de auditoria gerados no Colab
│   ├── lfp_soh_model.pkl          # Pipeline Scikit-Learn completo serializado
│   └── golden_dataset.csv         # Conjunto de teste holdout inédito para PyTest
├── controllers/              # Camada de Controle (Rotas REST & Transações)
│   └── prediction_controller.py   # Endpoints POST /predict, GET e DELETE /predictions
├── data/                     # Versionamento do dataset bruto para reprodutibilidade
│   └── ev_battery_health_lfp.csv  # Base EV Battery Health & Degradation (Kaggle)
├── database/                 # Diretório de persistência do banco SQLite (db.sqlite3)
├── ml/                       # Camada de Inteligência Artificial (Princípios SOLID)
│   ├── loader.py                  # Carregador (SRP): leitura e validação de features
│   ├── predictor.py               # Modelo (SRP/Singleton): carga do .pkl e inferência
│   └── evaluator.py               # Avaliador (SRP): cálculo de acurácia, precisão e recall
├── model/                    # Camada de Dados (ORM / SQLAlchemy & SQLite 3)
│   └── prediction.py              # Mapeamento ORM da tabela LFP_BATTERY_DIAGNOSES
├── notebook/                 # Experimentação e treinamento reprodutível
│   └── model_training.ipynb       # Pipeline Google Colab (10-Fold CV + GridSearchCV)
├── schemas/                  # DTOs, Validações Físicas Pydantic v2 & OpenAPI
│   └── prediction.py              # Contratos de entrada BMS, resposta e erro
├── tests/                    # Suíte Automatizada de Qualidade (PyTest)
│   ├── conftest.py                # Fixtures e isolamento de banco de testes
│   ├── test_model.py                # Quality Gate de desempenho do modelo (.pkl)
│   └── test_api.py                # Testes caixa-preta (Equivalência e Valor Limite)
├── app.py                    # Ponto de entrada Flask-OpenAPI3, CORS e rotas
├── requirements.txt          # Gerenciador de dependências Python
└── .flake8                   # Configuração de análise estática PEP-8
```

### 📂 Detalhamento das Camadas do Back-End

- **`ml/` (Camada de Machine Learning — SOLID):**
  - **`loader.py` (`Carregador`):** Lê arquivos CSV (como o `golden_dataset.csv`), valida a presença das $6$ colunas físicas e separa a matriz de entrada $X$ do vetor alvo $y$.
  - **`predictor.py` (`Modelo`):** Carrega o *pipeline* `.pkl` uma única vez em memória (*Singleton*) para baixa latência e executa `predict()` e `predict_proba()`.
  - **`evaluator.py` (`Avaliador`):** Calcula de forma padronizada as métricas de classificação (`accuracy`, `precision`, `recall` e `f1_score`) sobre conjuntos de validação.
- **`controllers/` (Controladores REST):**
  - **`prediction_controller.py`:** Orquestra a recepção dos indicadores BMS, aciona o módulo `Modelo.predizer()` e gerencia as transações (`commit`/`rollback`) de gravação, listagem e limpeza no SQLite.
- **`model/` (Mapeamento de Dados / ORM):**
  - **`prediction.py`:** Define a engine SQLite, a sessão transacional e a entidade relacional `LfpBatteryDiagnosis`, responsável por armazenar os parâmetros enviados e o diagnóstico emitido.
- **`schemas/` (Validação DTO & Swagger):**
  - **`prediction.py`:** Define `LfpBatteryInputSchema` com restrições físicas estritas (`ge` / `le`) para bloquear leituras absurdas de sensores antes mesmo da inferência (`HTTP 422`).

---

## 🛢️ Modelagem do Banco de Dados & DER

O banco de dados relacional **SQLite 3** (`database/db.sqlite3`) é gerenciado pelo ORM **SQLAlchemy 2.0**, garantindo histórico auditável de todas as análises de telemetria submetidas à API.

```mermaid
erDiagram
    LFP_BATTERY_DIAGNOSES {
        INTEGER id PK "Auto-incremento"
        INTEGER cycle_count "Ciclos acumulados [0 a 5000]"
        FLOAT battery_temp_c "Temperatura média (°C) [-20.0 a 65.0]"
        FLOAT internal_resistance_mohm "Resistência interna (mOhm) [1.0 a 250.0]"
        FLOAT fast_charge_pct "Percentual carga rápida (%) [0.0 a 100.0]"
        FLOAT avg_c_rate "Taxa média C-rate [0.05 a 5.0]"
        FLOAT depth_of_discharge_pct "Profundidade descarga (%) [5.0 a 100.0]"
        VARCHAR20 prediction_label "Diagnóstico: healthy ou degraded"
        FLOAT probability_degraded "Probabilidade de risco/degradação [0.0 a 1.0]"
        DATETIME created_at "Carimbo de Data/Hora UTC"
    }
```

---

## 📋 Detalhamento dos Parâmetros de Telemetria (BMS)

### 1. Atributos de Entrada (`LfpBatteryInputSchema`)

- **`cycle_count` (Integer / Obrigatório / $[0;\; 5000]\text{ ciclos}$):** Contagem acumulada de ciclos equivalentes de carga e descarga do banco LFP.
- **`battery_temp_c` (Float / Obrigatório / $[-20,0;\; 65,0]\;^\circ\text{C}$):** Temperatura operacional média das células medida pelos termistores do BMS. Altas temperaturas aceleram o crescimento da camada SEI e a perda de lítio ativo.
- **`internal_resistance_mohm` (Float / Obrigatório / $[1,0;\; 250,0]\;\text{m}\Omega$):** Resistência interna ôhmica e de polarização do banco. O aumento da impedância interna é um dos indicadores físicos mais confiáveis de envelhecimento em células $\text{LiFePO}_4$.
- **`fast_charge_pct` (Float / Obrigatório / $[0,0;\; 100,0]\;\%$):** Percentual de sessões de carregamento realizadas em regime rápido (alta corrente contínua).
- **`avg_c_rate` (Float / Obrigatório / $[0,05;\; 5,00]\;\text{C}$):** Taxa média de corrente normalizada pela capacidade nominal do banco (ex.: $1,0\text{ C}$ descarrega a bateria em $1\text{ hora}$).
- **`depth_of_discharge_pct` (Float / Obrigatório / $[5,0;\; 100,0]\;\%$):** Profundidade média de descarga ($\text{DoD}$) praticada em cada ciclo operacional.

### 2. Atributos de Saída Calculados pelo Modelo (`DiagnosisResponseSchema`)

- **`prediction_label` (String):** Classificação binária emitida pelo *pipeline*:
  - **`healthy` (`0`):** Banco LFP operando dentro da janela nominal de saúde e baixo risco.
  - **`degraded` (`1`):** Alerta preventivo de degradação acentuada ou risco elevado de falha.
- **`probability_degraded` (Float / $[0,0;\; 1,0]$):** Probabilidade posterior estimada pelo classificador de o banco pertencer à classe `degraded`.

---

## 🧠 Especificação do Sistema Inteligente & Pipeline de ML

### 1. Engenharia de Dados e Prevenção de *Data Leakage*

- **Dataset Base:** *EV Battery Health & Degradation Dataset* (`vinay24baghira` — Kaggle), filtrado exclusivamente para a química **`LFP`** ($\approx 12.500$ registros) e versionado em `data/ev_battery_health_lfp.csv`.
- **Prevenção de *Target Leakage*:** As colunas contínuas de alvo secundário (**`SOH`** e **`RUL`**) e identificadores são descartadas antes da divisão treino/teste ($80\% / 20\%$ estratificado com `seed = 7`).
- **Tratamento de Ruído e Escalas Distintas:** Como `cycle_count` ($0$ a $5000$) e `avg_c_rate` ($0,05$ a $5,0$) operam em ordens de grandeza muito distintas e a base contém falhas pontuais de sensores (*missing values*), o *pipeline* encapsula **`SimpleImputer(strategy="median")`** e **`StandardScaler` / `MinMaxScaler`** ajustados exclusivamente nos *folds* de treino (`StratifiedKFold(10)`), evitando *data leakage* e *train-serving skew*.

### 2. MVP Canvas, Critérios de Aceitação (BDD) & PerSpecML

- **História de Usuário:** *Como engenheiro de O&M de sistemas de armazenamento (BESS), quero submeter os $6$ indicadores operacionais do BMS de um banco $\text{LiFePO}_4$ à API preditiva para detectar precocemente unidades em processo de degradação ou risco de falha.*
- **Quality Gates (BDD):**
  - Rejeição automática (`HTTP 422`) de qualquer parâmetro fora das fronteiras físicas do BMS (ISO/IEC 25010 — *Proteção contra erros*).
  - Auditoria automatizada via `PyTest` sobre o `golden_dataset.csv` garantindo aderência aos *thresholds* mínimos de **Acurácia** ($\ge 0,88$) e **Recall** ($\ge 0,85$) antes de qualquer *release*.
- **Segurança e Privacidade (LGPD):** Base composta exclusivamente por telemetria físico-operacional de baterias, sem dados pessoais identificáveis (PII); sanitização estrita de *payloads* via Pydantic e suporte a CORS.

### 3. Pipeline de Ciência de Dados (`notebook/model_training.ipynb`)

O treinamento foi estruturado no Google Colab carregando o dataset diretamente via URL `raw` do GitHub para assegurar reprodutibilidade:

1. **Validação Cruzada Estratificada ($k = 10$):** Comparação sistemática entre **KNN**, **Árvore de Decisão (CART)**, **Naïve Bayes** e **SVM (RBF)** sob três regimes de escala (com imputação mediana integrada): dados originais (`-orig`), padronizados (`StandardScaler` — `-padr`) e normalizados (`MinMaxScaler` — `-norm`).
2. **Otimização de Hiperparâmetros:** Ajuste fino via `GridSearchCV` nos melhores candidatos utilizando o mesmo `StratifiedKFold(10)`.
3. **Exportação de Artefatos:** Persistência do conjunto de validação *holdout* inédito (`artifacts/golden_dataset.csv`) seguida do retreino completo e serialização do *pipeline* vencedor (`artifacts/lfp_soh_model.pkl`) para auditoria contínua.

---

## 🧪 Endpoints da API (Resumo RESTful)

| Categoria | Método | Rota | Descrição | Status Esperados |
| :--- | :---: | :--- | :--- | :--- |
| **Diagnóstico ML** | `POST` | `/api/v1/predict` | Executa a classificação LFP e persiste no SQLite | `200 OK`, `422 Unprocessable Entity`, `500` |
| **Histórico** | `GET` | `/api/v1/predictions` | Lista os $20$ diagnósticos mais recentes persistidos | `200 OK` |
| **Histórico** | `DELETE` | `/api/v1/predictions` | Remove todos os registros históricos do banco | `200 OK` |

---

## 📌 Sequência Recomendada para Testes da API (Workflow do Avaliador)

Para validar e testar a API no **Swagger UI** de forma fluida, siga a ordem sugerida abaixo:

1. **`GET /api/v1/predictions` (Passo Inicial Recomendado):** Execute esta rota primeiro para verificar o estado atual do banco SQLite e visualizar diagnósticos já registrados.
2. **`POST /api/v1/predict` (Cenário LFP Saudável):** Envie uma telemetria nominal (ex.: `cycle_count: 250`, `battery_temp_c: 24.0`, `internal_resistance_mohm: 12.5`, `fast_charge_pct: 10.0`, `avg_c_rate: 0.75`, `depth_of_discharge_pct: 45.0`) e observe o retorno `healthy` com status `200 OK`.
3. **`POST /api/v1/predict` (Cenário LFP Degradada):** Envie uma telemetria severa (ex.: `cycle_count: 3100`, `battery_temp_c: 46.5`, `internal_resistance_mohm: 88.0`, `fast_charge_pct: 82.0`, `avg_c_rate: 2.80`, `depth_of_discharge_pct: 92.0`) para validar a detecção preventiva `degraded`.
4. **`POST /api/v1/predict` (Teste de Fronteira Inválida):** Teste um valor fora do limite físico (ex.: `cycle_count: -1` ou `fast_charge_pct: 100.1`) para confirmar o bloqueio preventivo com `422 Unprocessable Entity`.
5. **`GET /api/v1/predictions` e `DELETE /api/v1/predictions`:** Consulte novamente para confirmar a persistência no SQLite e, se desejar, limpe os registros de teste.

---

## 🛡️ Garantia de Qualidade e Estratégia de Testes

### 1. Auditoria Automatizada do Modelo (`tests/test_model.py`)

Carrega o artefato serializado `artifacts/lfp_soh_model.pkl` e o conjunto inédito `artifacts/golden_dataset.csv`, validando automaticamente se **Acurácia** e **Recall** atendem aos limiares estabelecidos nos critérios de aceitação (BDD) antes de qualquer *release*.

### 2. Casos de Teste Caixa-Preta (`tests/test_api.py`)

Projetados aplicando **Particionamento em Classes de Equivalência** e **Análise do Valor Limite** sobre as fronteiras físicas do domínio LFP:

| Caso de Teste | Técnica | Condição Avaliada | Resultado Esperado |
| :--- | :--- | :--- | :--- |
| **CT01** | Partição Válida (Interior) | Todos os $6$ indicadores em valores operacionais nominais | `HTTP 200` + predição e gravação no SQLite |
| **CT02** | Valor Limite (Mínimo Válido) | Fronteira inferior exata de todos os atributos | `HTTP 200` + predição válida |
| **CT03** | Valor Limite (Máximo Válido) | Fronteira superior exata de todos os atributos | `HTTP 200` + predição válida |
| **CT04** | Valor Limite (Inválido Inferior) | `cycle_count = -1` ($< 0$) | `HTTP 422` (bloqueio pelo contrato Pydantic) |
| **CT05** | Valor Limite (Inválido Superior) | `fast_charge_pct = 100.1` ($> 100,0\%$) | `HTTP 422` (bloqueio pelo contrato Pydantic) |
| **CT06** | Valor Limite (Inválido Inferior) | `internal_resistance_mohm = 0.9` ($< 1,0\;\text{m}\Omega$) | `HTTP 422` |
| **CT07** | Valor Limite (Inválido Superior) | `depth_of_discharge_pct = 100.1` ($> 100,0\%$) | `HTTP 422` |
| **CT08** | Partição Inválida (Tipo) | String não numérica enviada em atributo numérico (`battery_temp_c = "alta"`) | `HTTP 422` |
| **CT09** | Integração (Persistência) | Consulta `GET /api/v1/predictions` após inferências | `HTTP 200` + lista de registros persistidos |

---

## ⚙️ Como Executar o Back-End Localmente

### 1. Clonar o Repositório

```bash
git clone https://github.com/lorragcc/solarstorage-lfp-backend.git
cd solarstorage-lfp-backend
```

### 2. Criar e Ativar o Ambiente Virtual (`venv`)

- **Windows (PowerShell / CMD):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
- **Linux / macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

> **Nota para Windows (PowerShell):** Caso receba um erro de permissão ao ativar o ambiente virtual (`ps1 não pode ser carregado`), execute o comando abaixo no PowerShell antes de ativar:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Ou utilize o terminal **Command Prompt (CMD)**.

### 3. Instalar Dependências

```bash
pip install -r requirements.txt
```

### 4. Executar Análise Estática e Testes Automatizados

```bash
# Validação de estilo e boas práticas PEP-8
flake8 .

# Execução dos testes de modelo (.pkl) e testes caixa-preta da API
pytest -v
```

### 5. Executar a Aplicação

```bash
python app.py
```

O servidor estará acessível em `http://127.0.0.1:5000`.

---

## 📑 Documentação Interativa (OpenAPI 3 / Swagger)

Com a API em execução, acesse no navegador:

- **Swagger UI:** [http://127.0.0.1:5000/openapi/swagger](http://127.0.0.1:5000/openapi/swagger)
- **RapiDoc:** [http://127.0.0.1:5000/openapi/rapidoc](http://127.0.0.1:5000/openapi/rapidoc)
- **Especificação JSON OpenAPI:** [http://127.0.0.1:5000/openapi/openapi.json](http://127.0.0.1:5000/openapi/openapi.json)
