
# ✨ Fundamentos de IA e AI Engineering 🚀

> *Da exploração dos dados à construção de soluções inteligentes: Machine Learning, IA Generativa e Engenharia de IA aplicados a um problema real de negócio.* 🩵

Bem-vindo(a) ao repositório da disciplina **Fundamentos de IA e AI Engineering**!

Neste projeto, desenvolvemos uma solução de previsão de cancelamento de clientes (*Customer Churn*) utilizando a base **Telco Customer Churn**, conectando conceitos de Ciência de Dados, Machine Learning, IA Generativa e Engenharia de Software.

Ao longo das sete aulas, percorremos diferentes etapas do ciclo de desenvolvimento de uma solução inteligente: desde a preparação do ambiente e exploração dos dados até a construção de modelos preditivos, integração com LLMs, modularização do código, revisão assistida por IA e testes automatizados.

O objetivo é compreender não apenas como desenvolver modelos de IA, mas também como estruturar soluções confiáveis, reproduzíveis, escaláveis e orientadas a problemas de negócio.

<img width="500" height="250" alt="gatinho criando" src="https://github.com/user-attachments/assets/437dd1a4-3084-4146-a603-6b4445a68875" />


---

## 🎯 Visão Geral do Projeto

O desafio consiste em identificar clientes com maior probabilidade de cancelar seus serviços de telecomunicações e utilizar essas informações para apoiar estratégias de retenção.

A solução foi organizada em três grandes componentes:

**1. Machine Learning — Predição de Churn**

Desenvolvimento de um pipeline de classificação para estimar a probabilidade de cancelamento de cada cliente, considerando características demográficas, contratuais, financeiras e de utilização dos serviços.

**2. IA Generativa — Estratégias Inteligentes de Retenção**

Integração de um LLM para gerar recomendações personalizadas de retenção para clientes prioritários, utilizando contexto estruturado, engenharia de prompts e respostas em JSON.

**3. AI Engineering — Engenharia e Qualidade de Software**

Transformação do código desenvolvido no notebook em um pacote Python modular, com revisão de código, persistência de modelos, utilização de agentes de código e testes automatizados com `pytest`.

---

## 📚 Trilha de Aprendizado — 7 Aulas

| Aula | Tema | Conteúdos e entregas |
|---|---|---|
| **01** | Ambiente e Reprodutibilidade | Ecossistema Python, `venv`, `pip`, `requirements.txt`, estrutura profissional de diretórios, `RANDOM_STATE`, dicionário de dados e carregamento da base. |
| **02** | Manipulação e Engenharia de Dados | Pandas, qualidade dos dados, tipagem, nulos, duplicados, outliers, criação de features, `train_test_split`, `ColumnTransformer` e prevenção de Data Leakage. |
| **03** | Machine Learning e Avaliação | Classificação vs. regressão, baseline, Regressão Logística, Random Forest, Gradient Boosting, validação cruzada, `GridSearchCV`, métricas de classificação, overfitting, underfitting e interpretabilidade. |
| **04** | Fundamentos de LLM e Engenharia de Prompt | Tokens, embeddings, contexto, temperatura, integração com Gemini, gerenciamento de credenciais, tratamento de erros, fallback, observabilidade e geração de JSON estruturado. |
| **05** | Arquitetura Híbrida e Decisão | Comparação entre regras, Machine Learning e LLMs, priorização de clientes, arquitetura ML + LLM, LGPD, alucinação, viés e critérios de sucesso de uma PoC. |
| **06** | Agentes de Código e Modularização | Engenharia de prompts para agentes de código, refatoração do notebook para pacote Python, `src/churn_ai/pipeline.py`, Git, branches, commits, Pull Requests e Human-in-the-Loop. |
| **07** | Code Review e Testes Automatizados | Revisão crítica de código gerado por IA, identificação de bugs, testes unitários, `pytest`, validação de casos-limite e confiabilidade do pipeline. |

---

## 🧠 Arquitetura da Solução

O projeto utiliza uma abordagem híbrida, combinando modelos preditivos tradicionais com IA Generativa.

```text
                 BASE DE DADOS
              Telco Customer Churn
                       |
                       v
             ENGENHARIA DE DADOS
          Limpeza e Feature Engineering
                       |
                       v
               MACHINE LEARNING
          Pré-processamento + Pipeline
                       |
                       v
              MODELO PREDITIVO
            Probabilidade de Churn
                       |
                       v
             PRIORIZAÇÃO DE CLIENTES
           Risco + Impacto para o negócio
                       |
                       v
                IA GENERATIVA
                  Gemini API
                       |
                       v
           RECOMENDAÇÕES DE RETENÇÃO
          Mensagem + Oferta + Canal
                       |
                       v
              REVISÃO HUMANA
              Human-in-the-Loop
```

**Por que utilizar uma arquitetura híbrida?**

- O Machine Learning realiza a classificação estruturada e estima probabilidades de cancelamento.
- O LLM é utilizado para interpretar o contexto dos clientes prioritários e gerar recomendações personalizadas.
- A combinação permite utilizar a IA Generativa de maneira mais direcionada, evitando chamadas desnecessárias para toda a base.
- A revisão humana contribui para a segurança e a qualidade das recomendações.

---

## 🛠️ Tecnologias e Ferramentas

| Categoria | Tecnologias |
|---|---|
| Linguagem | Python |
| Manipulação de dados | Pandas e NumPy |
| Machine Learning | Scikit-Learn |
| Visualização | Matplotlib e Seaborn |
| IA Generativa | Gemini API (`google-genai`) |
| Engenharia de Software | Git e GitHub |
| Modularização | Python Packages |
| Persistência | Joblib |
| Testes | Pytest |
| Ambiente | Google Colab e VS Code |

---

## 📁 Estrutura do Repositório

```text
Fundamentos_de_IA_e_Engenaria_de_Prompt/
│
├── artifacts/
│   └── churn_model_pipeline.pkl
│
├── data/
│   ├── raw/
│   │   └── Telco-Customer-Churn.csv
│   └── processed/
│
├── notebooks/
│   └── Case_Churn_ML_e_LLM.ipynb
│
├── src/
│   └── churn_ai/
│       ├── __init__.py
│       └── pipeline.py
│
├── tests/
│   └── test_churn_pipeline.py
│
├── requirements.txt
├── SETUP_AMBIENTE.md
└── README.md
```

**Observação:** Os diretórios e arquivos do projeto são construídos ao longo da execução do notebook. Alguns artefatos são gerados durante as etapas práticas.

---

## 🚀 Como Executar o Projeto

O projeto pode ser executado no Google Colab ou localmente, utilizando VS Code e Python.

### 1. Clone o repositório

```bash
git clone https://github.com/AnaRaquelCafe/Fundamentos_de_IA_e_Engenaria_de_Prompt.git

cd Fundamentos_de_IA_e_Engenaria_de_Prompt
```

### 2. Crie o ambiente virtual

**Windows:**

```powershell
py -3.12 -m venv .venv

.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Instale as dependências

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure a chave da API Gemini

A integração com o Gemini é opcional para a execução das etapas que não dependem de chamadas externas.

Configure a variável de ambiente `GEMINI_API_KEY` ou utilize o recurso Colab Secrets no Google Colab.

Exemplo no terminal:

```powershell
$env:GEMINI_API_KEY="SUA_CHAVE_API"
```

Caso a chave não esteja configurada ou ocorra uma falha na chamada externa, o notebook contempla um mecanismo de fallback determinístico para permitir a continuidade da demonstração.

**Importante:** Nunca compartilhe ou versione chaves de API no GitHub.

### 5. Execute os testes automatizados

Na raiz do projeto:

```bash
python -m pytest -v tests/test_churn_pipeline.py
```

---

## 🧪 Qualidade e Confiabilidade

A última etapa do projeto demonstra a importância de validar o código produzido com auxílio de inteligência artificial.

São trabalhados dois momentos:

**1. Code Review assistido por IA**

Utilização do Gemini para analisar criticamente o código modularizado, identificando possíveis problemas de implementação, mutabilidade, engenharia de atributos e boas práticas.

**2. Testes automatizados com Pytest**

A suíte oficial contempla dois testes:

| Teste | O que valida |
|---|---|
| `test_features_nao_mutam_entrada_e_convertem_target` | Verifica se a engenharia de atributos preserva o DataFrame original e converte corretamente a variável-alvo. |
| `test_pipeline_aceita_nulos_e_categoria_inedita` | Verifica se o pipeline suporta valores ausentes e categorias inéditas durante a inferência. |

**Resultado da execução validada no notebook:**

```text
tests/test_churn_pipeline.py::test_features_nao_mutam_entrada_e_convertem_target PASSED

tests/test_churn_pipeline.py::test_pipeline_aceita_nulos_e_categoria_inedita PASSED

========================= 2 passed =========================
```

Também realizamos uma demonstração controlada de um bug intencional para mostrar como um teste automatizado pode identificar uma implementação incorreta.

---

## 🔐 Boas Práticas Aplicadas

Durante o desenvolvimento, trabalhamos princípios importantes para projetos profissionais de IA:

- **Reprodutibilidade:** controle de aleatoriedade e organização de dependências.
- **Data Leakage:** separação adequada entre treino e teste, mantendo o pré-processamento dentro dos pipelines.
- **Segurança:** proteção de credenciais e atenção à LGPD.
- **Modularização:** separação entre notebook, código-fonte e testes.
- **Observabilidade:** acompanhamento de latência e estimativa de tokens nas chamadas ao LLM.
- **Fallback:** tratamento de falhas na integração com serviços externos.
- **Human-in-the-Loop:** revisão humana das recomendações geradas.
- **Qualidade de código:** revisão crítica e testes automatizados.

---

## 📓 Notebook Principal

O desenvolvimento completo está documentado no notebook:

**[Case_Churn_ML_e_LLM.ipynb](notebooks/Case_Churn_ML_e_LLM.ipynb)**

O notebook reúne explicações conceituais, implementação prática, experimentos, resultados e atividades relacionadas às sete aulas.

[![Abrir no Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnaRaquelCafe/Fundamentos_de_IA_e_Engenaria_de_Prompt/blob/main/notebooks/Case_Churn_ML_e_LLM.ipynb)

---

## 👩🏽‍💻 Autoria

Material desenvolvido para a disciplina **Fundamentos de IA e AI Engineering**.

**Ana Raquel**

Data Scientist

---

*Da exploração dos dados à engenharia de soluções inteligentes. Bora transformar dados em decisões? 🩵🚀*
