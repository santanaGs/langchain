# guia-langchain

Repositório de estudos focado em aprender **LangChain 1.x** na prática, com o Claude como modelo de linguagem.

A ideia é construir, passo a passo, desde a primeira chamada ao modelo até agentes, RAG, memória e LangGraph, escrevendo cada exemplo à mão e fazendo os exercícios de cada etapa.

## O que tem aqui

O roteiro completo está no [GUIA.md](GUIA.md). Cada etapa vira um arquivo `.py` na raiz do projeto:

| Etapa | Arquivo | Tema |
|---|---|---|
| 1 | `01_modelo.py` | Chamando o modelo |
| 2 | `02_prompts.py` | Prompts e templates |
| 3 | `03_saida_estruturada.py` | Saída estruturada |
| 4 | `04_ferramentas.py` | Ferramentas (tools) |
| 5 | `05_agente.py` | Agentes |
| 6 | `indice.py` | Índice vetorial com embeddings |
| 7 | `07_rag_classico.py` | RAG clássico |
| 8 | `08_rag_agente.py` | RAG com agente |
| 9 | `09_memoria.py` | Memória de conversa |
| 10 | `10_langgraph.py` | LangGraph |

## Como rodar

```bash
python -m venv .venv
source .venv/Scripts/activate   # Git Bash
# .venv\Scripts\Activate.ps1    # PowerShell

pip install -r requirements.txt
```

Crie um arquivo `.env` com a sua chave da Anthropic:

```env
ANTHROPIC_API_KEY=sua-chave-aqui
```

Depois rode a etapa que quiser, por exemplo:

```bash
python 01_modelo.py
```

## Tecnologias

- LangChain e LangGraph
- Claude (via `langchain-anthropic`)
- Embeddings com `sentence-transformers` (Hugging Face)
- `pypdf` para ler documentos
