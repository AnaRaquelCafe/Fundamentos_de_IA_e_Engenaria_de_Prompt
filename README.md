# ✨ Telco Customer Churn — Fundamentos de IA e AI Engineering 🌸

> *"Transformar dados brutos em decisões confiáveis fica muito mais leve quando o código é limpo, reprodutível e feito com carinho."* 💕

Bem-vindo(a) ao repositório do projeto **Telco Customer Churn**! Aqui reunimos a jornada completa das **Aulas 1 a 7**, conectando **Machine Learning clássico**, **IA Generativa**, **arquitetura híbrida**, **modularização em pacote**, **code review** e **testes automatizados** em um fluxo prático e gostoso de acompanhar.

---

<img width="500" height="250" alt="gatinho criando" src="https://github.com/user-attachments/assets/437dd1a4-3084-4146-a603-6b4445a68875" />


## 🌟 Visão Geral do Projeto

Nosso objetivo é prever o risco de cancelamento (*churn*) de clientes de telecomunicações (`blastchar/telco-customer-churn`) e apoiar ações de retenção de forma responsável, clara e escalável:

1. **Predição com Machine Learning:** Estimamos a probabilidade de *churn* com *pipelines* sem *data leakage*, validação cruzada e métricas que fazem sentido para o negócio.
2. **Apoio com IA Generativa (Arquitetura Híbrida):** Priorizamos os clientes com maior risco e potencial impacto financeiro, enviando apenas dados anonimizados (respeitando a LGPD) para gerar planos de retenção estruturados em **JSON**, com *fallback* seguro e observabilidade.
3. **Engenharia e Qualidade Contínua:** Levamos o código do notebook para um pacote Python organizado (`src/churn_ai/`), com revisão crítica (*human-in-the-loop*) e testes com `pytest`.

---

## 🗺️ Trilha de Aprendizado (Aulas 1 a 7)

| Aula | Tema Principal | O que construímos por aqui |
| :--- | :--- | :--- |
| **Aula 1** | **Ambiente & Reprodutibilidade** | Estrutura de pastas, `venv`, `requirements.txt`, `RANDOM_STATE = 42` e dicionário do *Telco Customer Churn*. |
| **Aula 2** | **Dados & Feature Engineering** | Limpeza de `TotalCharges`, tratamento de nulos/duplicados, criação de *features* de domínio e `ColumnTransformer` sem *data leakage*. |
| **Aula 3** | **Modelagem & Avaliação** | Classificação vs. regressão, *baseline*, `StratifiedKFold`, `GridSearchCV`, matriz de confusão, curvas ROC e interpretabilidade. |
| **Aula 4** | **LLMs & Engenharia de Prompts** | Tokens, *embeddings*, contexto, temperatura, credenciais seguras, chamadas com *fallback* e saída em JSON estruturado. |
| **Aula 5** | **Decisão & Arquitetura Híbrida** | Comparativo entre regras, ML e LLM, fila prioritária de retenção, riscos (alucinação, viés, LGPD) e critérios de PoC. |
| **Aula 6** | **Pacote, Git & Human-in-the-Loop** | Refatoração para `src/churn_ai/pipeline.py`, fila de revisão humana, persistência com `joblib` e fluxo de *branch* / *PR*. |
| **Aula 7** | **Code Review & Testes (`pytest`)** | Auditoria de *bugs* comuns (como mutação de `DataFrame` e *leakage*) e suíte de testes para casos-limite. |

---

## 📁 Estrutura do Repositório

```text
├── artifacts/               # Modelos treinados e artefatos serializados (.joblib)
├── data/
│   ├── raw/                 # Base original do Telco Customer Churn
│   └── processed/           # Dados tratados (quando aplicável)
├── notebooks/               # Notebook principal com o passo a passo das aulas
├── src/
│   └── churn_ai/            # Pacote modular (__init__.py e pipeline.py)
├── tests/                   # Testes automatizados com pytest
├── requirements.txt         # Dependências do projeto
├── SETUP_AMBIENTE.md        # Guia rápido de configuração local
└── README.md                # Você está aqui! ✨
```

---

## 🚀 Como Rodar o Projeto com Tranquilidade

### 1. Crie e ative seu ambiente virtual
```bash
python3 -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\Activate.ps1
```

### 2. Instale as dependências
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure sua chave da API (opcional para a parte de LLM)
Se quiser testar a chamada ao modelo Gemini em tempo real, configure a variável de ambiente `GEMINI_API_KEY` (ou use o *Colab Secrets* no Google Colab). Caso a chave não esteja configurada ou ocorra alguma falha de rede, o projeto ativa automaticamente um ***fallback* determinístico** para você continuar testando sem travar! 🛟

### 4. Execute os testes automatizados
```bash
pytest -v
```

---

## 💛 Boas Práticas que Cultivamos Neste Projeto

* **Sem *data leakage*:** A divisão treino/teste estratificada vem antes de qualquer ajuste de imputação, escala ou codificação.
* **Cuidado com os dados e com a LGPD:** Evitamos enviar dados pessoais identificáveis (PII) para APIs externas e validamos o formato do JSON retornado.
* **Revisão humana sempre por perto:** Casos de alto risco ou maior incerteza podem seguir para validação humana (*human-in-the-loop*) antes de qualquer ação com o cliente.

---

Feito com dedicação, curiosidade e boas práticas de engenharia. Bons estudos e ótimos experimentos! ✨🌷
