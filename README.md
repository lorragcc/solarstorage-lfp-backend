# SolarStorage — LFP Battery Health ML (Back-End)

API REST desenvolvida em **Python / Flask-OpenAPI3** com *pipeline* de **Machine Learning (`Scikit-Learn`)** embarcado para diagnóstico preditivo do Estado de Saúde (*State of Health* — SoH) de bancos de baterias de Fosfato de Ferro-Lítio ($\text{LiFePO}_4$).

* **Repositório Front-End (Interface Web):** [`solarstorage-lfp-frontend`](https://github.com/lorragcc/solarstorage-lfp-frontend)
* **Documentação Interativa da API (Swagger UI):** disponível em `http://127.0.0.1:5000/openapi/swagger` após iniciar o servidor.

---

## 1. Contexto Técnico e Engenharia do Problema

Diferente de químicas como NMC ou LCO, a curva de tensão de circuito aberto (OCV) das baterias **LFP ($\text{LiFePO}_4$)** apresenta um platô muito plano entre $20\%$ e $80\%$ de estado de carga ($\approx 3,20\text{ V}$ a $3,35\text{ V}$ por célula). Por esse motivo, estimar a degradação apenas por limiares fixos de tensão é impreciso, exigindo modelos multivariados que cruzem histórico térmico, contagem de ciclos, regime de recarga rápida e taxa de descarga.

* **Dataset Base:** *State of Health (SoH) Estimation for NMC & LFP Batteries (10k Samples)* (Kaggle), filtrado exclusivamente para a química `LFP` e versionado em `data/battery_degradation_lfp.csv`.
* **Definição da Classe Alvo ($Y$):** Como o fim de vida útil (*End of Life* — EoL) normativo em sistemas de armazenamento ocorre em $\text{SoH} = 80,0\%$, o modelo atua de forma preventiva com limiar de alerta em $\text{SoH} = 85,0\%$:
  * `0` (**`healthy`**): $\text{SoH} \ge 85,0\%$ (operação nominal).
  * `1` (**`degraded`**): $\text{SoH} < 85,0\%$ (alerta preventivo de degradação).
* **Prevenção de *Data Leakage*:** A coluna contínua `SoH_Percent` e identificadores são descartados imediatamente após a geração do rótulo binário e **antes** da separação estratificada entre treino e teste ($80\% / 20\%$).

---

## 2. Especificação Ágil e de Sistemas Inteligentes

### 2.1 MVP Canvas — *SolarStorage LFP-Health ML*

| Bloco | Definição |
| :--- | :--- |
| **Proposta de Valor** | Diagnosticar preventivamente a degradação de bancos de baterias $\text{LiFePO}_4$ a partir da telemetria operacional do BMS, apoiando decisões de manutenção antes da perda crítica de capacidade. |
| **Personas** | Engenheiro de Operação e Manutenção (O&M) de Usinas Solares/BESS e Gestor de Ativos de Armazenamento. |
| **Jornadas Principais** | 1. Submeter os $6$ indicadores operacionais do banco LFP via API REST ou interface web.<br>2. Obter em tempo real a classificação (`healthy` ou `degraded`), a probabilidade associada e o histórico persistido. |
| **Métricas de Validação** | Acurácia $\ge 88\%$, *Recall* da classe `degraded` $\ge 85\%$ e latência de inferência $< 100\text{ ms}$. |

### 2.2 História de Usuário e Critérios de Aceitação (BDD)

> **História de Usuário:**  
> **Como** engenheiro de manutenção de sistemas de armazenamento (BESS),  
> **quero** submeter os indicadores operacionais acumulados de um banco de baterias $\text{LiFePO}_4$ em uma API integrada a um modelo preditivo,  
> **para** identificar antecipadamente unidades em processo de degradação ($\text{SoH} < 85\%$) e programar intervenções preventivas.

```gherkin
Funcionalidade: Diagnóstico Preditivo de Saúde de Baterias LFP

  Cenário: Classificação bem-sucedida de banco de baterias LFP em operação
    Dado que o modelo de classificação LFP está carregado em memória na API
    E os 6 indicadores operacionais respeitam os limites físicos do BMS
    Quando o cliente envia uma requisição POST para "/api/v1/predict"
    Então a API retorna status HTTP 200
    E a resposta apresenta a classe predita ("healthy" ou "degraded") e a probabilidade de degradação
    E o diagnóstico é persistido no banco de dados SQLite

  Cenário: Rejeição de parâmetros fora dos limites físicos (ISO/IEC 25010 - Proteção contra erros)
    Dado que o cliente informa uma proporção de carga rápida inválida (Fast_Charge_Ratio = 1.25) ou ciclos negativos
    Quando o cliente envia a requisição POST para "/api/v1/predict"
    Então a API bloqueia a inferência e retorna status HTTP 422 (Unprocessable Entity)
    E detalha qual atributo violou os limites físicos do domínio

  Cenário: Auditoria automatizada de desempenho antes de release (Quality Gate)
    Dado o conjunto de teste estratificado (Golden Dataset LFP)
    Quando a suíte PyTest executa a verificação do artefato serializado (.pkl)
    Então a acurácia global deve ser maior ou igual a 0.88
    E o recall da classe "degraded" deve ser maior ou igual a 0.85
```

### 2.3 Matriz PerSpecML e ML Canvas

| Dimensão | Especificação Técnica |
| :--- | :--- |
| **Tarefa de ML** | Classificação supervisionada binária (`healthy` vs. `degraded`) sobre dados tabulares numéricos. |
| **Atributos de Entrada ($X$)** | `Battery_Capacity_kWh` ($[20; 200]\text{ kWh}$), `Vehicle_Age_Months` ($[0; 180]$), `Total_Charging_Cycles` ($[0; 5000]$), `Avg_Temperature_C` ($[-10; 60]^\circ\text{C}$), `Fast_Charge_Ratio` ($[0; 1]$) e `Avg_Discharge_Rate_C` ($[0,1; 5,0]\text{ C}$). |
| **Modo de Inferência** | *On-line* síncrono via endpoint REST (`POST /api/v1/predict`), com *pipeline* `.pkl` embarcado em memória (padrão *Singleton*). |
| **Engenharia de Atributos** | Encapsulamento via `sklearn.pipeline.Pipeline` com `StandardScaler` / `MinMaxScaler` ajustados exclusivamente no conjunto de treino. |
| **Segurança e Privacidade (LGPD)** | Base composta exclusivamente por telemetria físico-operacional de baterias, sem dados pessoais identificáveis (PII); sanitização estrita de *payloads* via Pydantic e suporte a CORS. |

---

## 3. Pipeline de Ciência de Dados (`notebook/model_training.ipynb`)

O treinamento foi estruturado no Google Colab carregando o dataset diretamente via URL `raw` do GitHub para assegurar reprodutibilidade:

1. **Validação Cruzada Estratificada ($k = 10$):** Comparação sistemática entre **KNN**, **Árvore de Decisão**, **Naïve Bayes** e **SVM (RBF)** sob três regimes de escala: dados originais, padronizados (`StandardScaler`) e normalizados (`MinMaxScaler`).
2. **Otimização de Hiperparâmetros:** Ajuste fino via `GridSearchCV` nos melhores candidatos.
3. **Exportação de Artefatos:** Persistência do *pipeline* vencedor retreinado (`artifacts/lfp_soh_model.pkl`) e do conjunto de validação *holdout* (`artifacts/golden_dataset.csv`) para auditoria contínua.

---

## 4. Arquitetura do Back-End (Princípios SOLID)

```text
solarstorage-lfp-backend/
├── app.py                         # Inicialização Flask-OpenAPI3, CORS e registro de rotas
├── requirements.txt               # Dependências do projeto
├── .flake8                        # Regras de análise estática PEP-8
├── data/
│   └── battery_degradation_lfp.csv
├── notebook/
│   └── model_training.ipynb
├── artifacts/
│   ├── lfp_soh_model.pkl          # Pipeline Scikit-Learn serializado
│   └── golden_dataset.csv         # Base de referência para Quality Gate
├── database/
│   └── db.sqlite3                 # Banco relacional SQLite (gerado em execução)
├── ml/
│   ├── loader.py                  # Carregador (SRP): leitura e separação de features/alvo
│   ├── predictor.py               # Modelo (SRP/Singleton): carga do .pkl e predição
│   └── evaluator.py               # Avaliador (SRP): cálculo de acurácia, precisão e recall
├── model/
│   └── prediction.py              # Entidade SQLAlchemy (LfpBatteryDiagnosis)
├── schemas/
│   └── prediction.py              # Contratos Pydantic com validação de faixas físicas
├── controllers/
│   └── prediction_controller.py   # Rotas REST (/api/v1/predict e /api/v1/predictions)
└── tests/
    ├── conftest.py                # Fixtures PyTest e isolamento do banco de testes
    ├── test_model.py              # Auditoria automatizada de métricas (Quality Gate)
    └── test_api.py                # Testes caixa-preta (Equivalência e Valor Limite)
```

---

## 5. Garantia de Qualidade e Estratégia de Testes

### 5.1 Casos de Teste Caixa-Preta (`tests/test_api.py`)

Projetados aplicando **Particionamento em Classes de Equivalência** e **Análise do Valor Limite** sobre as fronteiras físicas do domínio LFP:

| Caso de Teste | Técnica | Condição Avaliada | Resultado Esperado |
| :--- | :--- | :--- | :--- |
| **CT01** | Partição Válida (Interior) | Todos os $6$ indicadores em valores operacionais nominais | `HTTP 200` + predição e gravação no SQLite |
| **CT02** | Valor Limite (Mínimo Válido) | Fronteira inferior exata de todos os atributos | `HTTP 200` + predição válida |
| **CT03** | Valor Limite (Máximo Válido) | Fronteira superior exata de todos os atributos | `HTTP 200` + predição válida |
| **CT04** | Valor Limite (Inválido Inferior) | `Total_Charging_Cycles = -1` ($< 0$) | `HTTP 422` (bloqueio pelo contrato Pydantic) |
| **CT05** | Valor Limite (Inválido Superior) | `Fast_Charge_Ratio = 1.01` ($> 1,0$) | `HTTP 422` (bloqueio pelo contrato Pydantic) |
| **CT06** | Valor Limite (Inválido Inferior) | `Avg_Temperature_C = -10.1` ($< -10,0^\circ\text{C}$) | `HTTP 422` |
| **CT07** | Valor Limite (Inválido Superior) | `Avg_Discharge_Rate_C = 5.1` ($> 5,0\text{ C}$) | `HTTP 422` |
| **CT08** | Partição Inválida (Tipo) | String não numérica enviada em atributo numérico | `HTTP 422` |
| **CT09** | Integração (Persistência) | Consulta `GET /api/v1/predictions` após inferências | `HTTP 200` + lista de registros persistidos |

---

## 6. Como Executar e Validar Localmente

### Pré-requisitos

* Python $3.10$ ou superior instalado.
* Artefatos `lfp_soh_model.pkl` e `golden_dataset.csv` presentes na pasta `artifacts/`.

### Passo 1: Instalação do Ambiente

```bash
git clone https://github.com/lorragcc/solarstorage-lfp-backend.git
cd solarstorage-lfp-backend

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### Passo 2: Execução dos Quality Gates (Análise Estática e Testes)

```bash
# Validação de estilo e boas práticas (PEP-8)
flake8 .

# Auditoria de desempenho do modelo (.pkl) e testes caixa-preta da API
pytest -v
```

### Passo 3: Inicialização da API REST

```bash
python app.py
```

A API estará disponível em `http://127.0.0.1:5000` e a interface interativa **Swagger UI** poderá ser acessada em `http://127.0.0.1:5000/openapi/swagger`.
