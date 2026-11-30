# Guia de LangChain, passo a passo

Roteiro para aprender **LangChain 1.x** a partir do que você já fez no [chatbot-rag](../chatbot-rag/README.md). Os exemplos usam o mesmo PDF da Briga do Biel, o mesmo modelo de embeddings e o mesmo Claude. Assim dá para comparar o RAG "feito na mão" com a versão em LangChain.

**Como usar:** cada etapa tem os conceitos, um **passo a passo** (qual arquivo criar, onde criar e como rodar), o código completo e a explicação do que cada parte faz. Todos os arquivos ficam direto na pasta `guia-langchain`, ao lado deste guia (veja a [estrutura da pasta](#estrutura-da-pasta)). **Digite o código em vez de copiar e colar.** Depois de rodar, faça os exercícios: é mudando o código que você aprende de verdade.

## Estrutura da pasta

Ao final do guia, as pastas vão ficar assim:

```text
estudos/
├── chatbot-rag/
│   └── data/
│       └── brigadobiel.pdf      ← PDF usado nas etapas 6 a 9 (não precisa copiar)
└── guia-langchain/              ← TODOS os arquivos do guia ficam aqui, sem subpastas
    ├── .venv/                   ← criado na etapa 0
    ├── .env                     ← criado na etapa 0
    ├── .gitignore               ← criado na etapa 0
    ├── requirements.txt         ← criado na etapa 0
    ├── README.md                ← apresentação do repositório
    ├── GUIA.md                  ← este guia
    ├── 01_modelo.py             ← etapa 1
    ├── 02_prompts.py            ← etapa 2
    ├── 03_saida_estruturada.py  ← etapa 3
    ├── 04_ferramentas.py        ← etapa 4
    ├── 05_agente.py             ← etapa 5
    ├── indice.py                ← etapa 6 (sem número: é importado pelas etapas 7 a 9)
    ├── 07_rag_classico.py       ← etapa 7
    ├── 08_rag_agente.py         ← etapa 8
    ├── 09_memoria.py            ← etapa 9
    └── 10_langgraph.py          ← etapa 10
```

**Como criar um arquivo** (escolha um jeito):
- **No VS Code:** no Explorer (barra lateral), passe o mouse sobre a pasta `GUIA-LANGCHAIN`, clique no ícone **New File** e digite o nome (por exemplo, `01_modelo.py`). Confira que ele apareceu no mesmo nível do `GUIA.md`, e não dentro do `.venv`.
- **No terminal** (já dentro de `guia-langchain`): `New-Item 01_modelo.py`

**Como rodar** qualquer etapa: com o terminal na pasta `guia-langchain` e o ambiente virtual ativo (aparece `(.venv)` no começo da linha), rode `python nome_do_arquivo.py`.

## Sumário

- [Estrutura da pasta](#estrutura-da-pasta)
- [O que é LangChain (e onde o RAG entra)](#o-que-é-langchain-e-onde-o-rag-entra)
- [Etapa 0: preparar o ambiente](#etapa-0-preparar-o-ambiente)
- [Etapa 1: conversar com um modelo](#etapa-1-conversar-com-um-modelo)
- [Etapa 2: prompts e chains](#etapa-2-prompts-e-chains)
- [Etapa 3: saída estruturada](#etapa-3-saída-estruturada)
- [Etapa 4: ferramentas](#etapa-4-ferramentas)
- [Etapa 5: agentes](#etapa-5-agentes)
- [Etapa 6: indexação](#etapa-6-indexação)
- [Etapa 7: RAG clássico](#etapa-7-rag-clássico)
- [Etapa 8: RAG com agente](#etapa-8-rag-com-agente)
- [Etapa 9: memória de conversa](#etapa-9-memória-de-conversa)
- [Etapa 10: LangGraph](#etapa-10-langgraph)
- [Etapa 11: LangSmith](#etapa-11-langsmith)
- [Projeto final](#projeto-final)
- [Cuidado com conteúdo desatualizado](#cuidado-com-conteúdo-desatualizado)
- [Problemas comuns](#problemas-comuns)
- [Referências](#referências)

---

## O que é LangChain (e onde o RAG entra)

**RAG é uma técnica.** **LangChain é um framework** com peças prontas para construir aplicações com LLMs, incluindo RAG.

| Parte do ecossistema | Para que serve |
|----------------------|----------------|
| **LangChain** | Peças prontas (modelos, prompts, loaders, vector stores, ferramentas) e o `create_agent` |
| **LangGraph** | O motor por baixo dos agentes. Usado direto para montar fluxos próprios |
| **LangSmith** | Plataforma para ver, depurar e avaliar cada execução |

Seu chatbot-rag, peça por peça:

| No seu projeto | Arquivo | Equivalente no LangChain |
|----------------|---------|--------------------------|
| `pypdf` para ler o PDF | `ingest.py` | `PyPDFLoader` |
| Divisão manual (600 caracteres, 100 de sobreposição) | `ingest.py` | `RecursiveCharacterTextSplitter` |
| `SentenceTransformer(...).encode()` | `ingest.py` | `HuggingFaceEmbeddings` |
| `chunks.json` + `embeddings.npy` + produto escalar no NumPy | `retriever.py` | `InMemoryVectorStore` (ou Chroma, FAISS) |
| `anthropic.Anthropic().messages.create()` | `llm.py` | `init_chat_model("anthropic:...")` |
| Prompt com contexto numerado `[1]`, `[2]` | `llm.py` | `ChatPromptTemplate` |

---

## Etapa 0: preparar o ambiente

Abra o terminal nesta pasta (`estudos/guia-langchain`). No VS Code: **File → Open Folder** e escolha `guia-langchain`; depois **Terminal → New Terminal**. O terminal já abre na pasta certa. Para conferir, rode `pwd`: o caminho deve terminar em `guia-langchain`.

Todos os arquivos desta etapa (`requirements.txt`, `.env`, `.gitignore`) ficam **na raiz de `guia-langchain`**, ao lado deste guia.

**1. Crie e ative o ambiente virtual**

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\activate
```

O ambiente virtual isola os pacotes deste estudo dos do chatbot-rag, para as versões não brigarem.

Depois de ativar, o terminal mostra `(.venv)` no começo da linha. **Toda vez que abrir um terminal novo, ative de novo.**

No VS Code, aponte o editor para esse ambiente: `Ctrl+Shift+P` → **Python: Select Interpreter** → escolha o que tem `.venv`. Assim os imports param de aparecer sublinhados em amarelo.

**2. Crie o `requirements.txt`**

Arquivo: `guia-langchain/requirements.txt`

```text
langchain>=1.0
langchain-anthropic>=1.0
langchain-community>=0.4
langchain-huggingface>=1.0
langchain-text-splitters>=1.0
langgraph>=1.0
sentence-transformers>=3.0
pypdf>=5.0
python-dotenv>=1.0
```

| Pacote | Para quê |
|--------|----------|
| `langchain` | Núcleo: `init_chat_model`, `create_agent`, `@tool` |
| `langchain-anthropic` | Integração com o Claude |
| `langchain-community` | Loaders de documentos (inclui o de PDF) |
| `langchain-huggingface` | Embeddings com Sentence Transformers |
| `langchain-text-splitters` | Divisão de texto em trechos |
| `langgraph` | Grafos e memória (já vem com o `langchain`, mas fica explícito) |
| `sentence-transformers`, `pypdf`, `python-dotenv` | Os mesmos que você já usa |

> O LangChain é dividido em vários pacotes de propósito: você instala só as integrações que usa.

**3. Instale**

```powershell
pip install -r requirements.txt
```

**4. Crie o `.env` e o `.gitignore`**

Os dois ficam em `guia-langchain/`. Repare que o nome começa com ponto e não tem extensão (é `.env`, e não `env.txt`).

`.env` (a mesma chave do chatbot-rag):

```text
ANTHROPIC_API_KEY=sua-chave-aqui
```

`.gitignore`:

```text
.venv/
.env
__pycache__/
```

**Pronto quando** este comando mostrar uma versão 1.x:

```powershell
python -c "import langchain; print(langchain.__version__)"
```

---

## Etapa 1: conversar com um modelo

📚 [Models](https://docs.langchain.com/oss/python/langchain/models)

**Passo a passo**
1. Crie o arquivo `guia-langchain/01_modelo.py` (na mesma pasta do GUIA.md, não dentro do `.venv`).
2. Digite o código abaixo.
3. Com o `(.venv)` ativo e o terminal em `guia-langchain`, rode:
   ```powershell
   python 01_modelo.py
   ```

**Pronto quando** aparecerem, em ordem: a resposta `1)` sobre LangChain, a resposta `2)` do atendente da doceria, a linha `Tokens usados: {...}` e os números de 1 a 5 surgindo aos poucos (streaming).

**Conceitos**
- `init_chat_model("provedor:modelo")` cria um modelo de qualquer provedor com **a mesma interface**. Trocar Claude por GPT ou por um modelo local é trocar uma string.
- **Mensagens**: `SystemMessage` (instruções), `HumanMessage` (usuário) e `AIMessage` (resposta do modelo).
- Três formas de chamar que valem para quase tudo no LangChain:
  - `invoke(entrada)`: uma chamada, uma resposta.
  - `stream(entrada)`: a resposta chega em pedaços.
  - `batch([entradas])`: várias chamadas em paralelo.

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

load_dotenv()

model = init_chat_model("anthropic:claude-haiku-5-5", temperature=0)

# 1) Chamada mais simples: uma string
resposta = model.invoke("Explique o que é LangChain em uma frase.")
print("1)", resposta.content, "\n")

# 2) Com mensagens
mensagens = [
    SystemMessage("Você é um atendente simpático de uma doceria. Responda em até 2 frases."),
    HumanMessage("Vocês fazem brigadeiro para festa?"),
]
resposta = model.invoke(mensagens)
print("2)", resposta.content, "\n")
print("Tokens usados:", resposta.usage_metadata, "\n")

# 3) Streaming
print("3) ", end="")
for pedaco in model.stream("Conte até 5, um número por linha."):
    print(pedaco.text, end="", flush=True)
print()
```

**O que está acontecendo**

1. **`load_dotenv()`** lê o `.env` e coloca a `ANTHROPIC_API_KEY` nas variáveis de ambiente. O pacote `langchain-anthropic` procura a chave lá sozinho, então você nunca passa a chave no código.
2. **`init_chat_model("anthropic:claude-haiku-5-5", temperature=0)`**: a parte antes dos dois-pontos diz qual integração carregar (`langchain-anthropic`), e a parte depois é o nome do modelo. `temperature=0` deixa as respostas mais previsíveis, o que é bom para atendimento e RAG.
3. **`model.invoke("...")`** com uma string: o LangChain converte a string numa `HumanMessage` e envia. O retorno é um **`AIMessage`**, e o texto fica em `.content`.
4. **Lista de mensagens**: o `SystemMessage` define o comportamento (é o `system=` que você passava no SDK da Anthropic) e o `HumanMessage` é a pergunta. Para simular uma conversa, você pode intercalar `HumanMessage` e `AIMessage` na lista.
5. **`resposta.usage_metadata`**: tokens de entrada e de saída. Serve para acompanhar o custo.
6. **`model.stream(...)`** devolve um gerador. Cada `pedaco` é um `AIMessageChunk` com um pedacinho do texto em `.text`. O `end=""` evita a quebra de linha entre pedaços, e o `flush=True` força o terminal a mostrar na hora.

**Compare** com o seu [llm.py](../chatbot-rag/src/chatbot_rag/llm.py): lá você criava o cliente `anthropic.Anthropic()` e chamava `messages.create(...)`. Aqui a chamada é a mesma para qualquer provedor.

**Exercícios**
1. Mude o `SystemMessage` para o bot responder como um pirata.
2. Imprima `resposta.response_metadata` e veja o que vem junto da resposta.
3. Rode a mesma pergunta 3 vezes com `temperature=1` e compare.

---

## Etapa 2: prompts e chains

📚 [Prompt templates](https://python.langchain.com/docs/concepts/prompt_templates/) · [LCEL](https://python.langchain.com/docs/concepts/lcel/)

**Passo a passo**
1. Crie o arquivo `guia-langchain/02_prompts.py`.
2. Digite o código abaixo.
3. Rode:
   ```powershell
   python 02_prompts.py
   ```

**Pronto quando** aparecer primeiro uma lista com `SystemMessage(...)` e `HumanMessage(...)` já preenchidas (sem chamar o modelo), depois as respostas sobre ganache e list comprehension e, por fim, duas linhas começando com `-` (buraco negro e pão).

**Conceitos**
- `ChatPromptTemplate`: um prompt com `{variáveis}`, reutilizável. Substitui as f-strings.
- **Chain com `|`**: `prompt | model | parser`. A saída de uma peça vira a entrada da próxima. Esse estilo se chama **LCEL** (LangChain Expression Language).
- `StrOutputParser`: transforma o `AIMessage` em uma string simples.

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

model = init_chat_model("anthropic:claude-haiku-5-5", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Você é um especialista em {area}. Responda de forma didática, em até 3 frases."),
    ("human", "{pergunta}"),
])

# Ver o que o template gera, sem chamar o modelo
print(prompt.invoke({"area": "confeitaria", "pergunta": "O que é ganache?"}).to_messages(), "\n")

chain = prompt | model | StrOutputParser()

print(chain.invoke({"area": "confeitaria", "pergunta": "O que é ganache?"}), "\n")
print(chain.invoke({"area": "Python", "pergunta": "O que é uma list comprehension?"}), "\n")

respostas = chain.batch([
    {"area": "astronomia", "pergunta": "O que é um buraco negro?"},
    {"area": "culinária", "pergunta": "Por que o pão cresce?"},
])
for r in respostas:
    print("-", r)
```

**O que está acontecendo**

1. **`ChatPromptTemplate.from_messages([...])`**: cada tupla é `(papel, texto)`. `"system"` vira `SystemMessage` e `"human"` vira `HumanMessage`. O que está entre `{}` é preenchido depois.
2. **`prompt.invoke({...})`**: o template também é uma "peça" com `invoke`. Ele recebe um dicionário com as variáveis e devolve as mensagens já preenchidas. Imprimir isso ajuda muito a depurar: você vê exatamente o que vai para o modelo.
3. **`prompt | model | StrOutputParser()`**: o `|` cria uma chain.
   - O dicionário entra no `prompt`, que devolve as mensagens.
   - As mensagens entram no `model`, que devolve um `AIMessage`.
   - O `AIMessage` entra no `StrOutputParser`, que devolve só o texto (`str`).
4. **A chain é reutilizável**: o mesmo objeto responde sobre confeitaria ou Python, só mudando o dicionário.
5. **`chain.batch([...])`**: roda várias entradas **em paralelo** e devolve as respostas na mesma ordem. É mais rápido que um `for` com `invoke`.

> Qualquer peça do LangChain (prompt, modelo, parser, retriever, a própria chain) tem `invoke`, `stream` e `batch`. Por isso elas se encaixam com `|`.

**Exercícios**
1. Adicione uma variável `{tom}` (formal ou informal) ao template.
2. Troque `chain.invoke` por um `for` com `chain.stream(...)`. Repare que, com o `StrOutputParser`, cada pedaço já é uma `str`.

---

## Etapa 3: saída estruturada

📚 [Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)

**Passo a passo**
1. Crie o arquivo `guia-langchain/03_saida_estruturada.py`.
2. Digite o código abaixo. O `pydantic` não precisa ser instalado: ele já vem como dependência do `langchain`.
3. Rode:
   ```powershell
   python 03_saida_estruturada.py
   ```

**Pronto quando** aparecer `<class '__main__.Pedido'>`, um JSON com `"nome_cliente": "Marina"`, `"quantidade": 200` e `"ocasiao": "festa"`, e a linha final `Cliente: Marina | Quantidade: 200`.

**Conceitos**
- `model.with_structured_output(MinhaClasse)` faz o modelo devolver um **objeto Pydantic validado**, em vez de texto livre.
- Usos comuns: extrair dados de mensagens, classificar e gerar JSON para outra API.

```python
from typing import Literal

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

load_dotenv()

model = init_chat_model("anthropic:claude-haiku-5-5", temperature=0)


class Pedido(BaseModel):
    """Pedido de brigadeiros feito por um cliente."""

    nome_cliente: str = Field(description="Nome de quem está pedindo")
    sabores: list[str] = Field(description="Sabores pedidos")
    quantidade: int = Field(description="Quantidade total de brigadeiros")
    data_entrega: str | None = Field(default=None, description="Data de entrega, se informada")
    ocasiao: Literal["festa", "presente", "consumo próprio"] = Field(description="Ocasião do pedido")


extrator = model.with_structured_output(Pedido)

mensagem = (
    "Oi, aqui é a Marina! Queria 200 brigadeiros pro aniversário do meu filho "
    "no sábado, metade de ninho com uva e metade tradicional."
)

pedido = extrator.invoke(mensagem)

print(type(pedido))
print(pedido.model_dump_json(indent=2))
print("\nCliente:", pedido.nome_cliente, "| Quantidade:", pedido.quantidade)
```

**O que está acontecendo**

1. **A classe `Pedido`** descreve o formato que você quer. O LangChain a converte num *schema* (JSON Schema) e envia ao modelo:
   - A **docstring da classe** diz ao modelo o que o objeto representa.
   - Cada **`Field(description=...)`** é uma instrução para aquele campo.
   - Os **tipos** viram regras: `int` obriga um número, `list[str]` uma lista de textos.
   - **`str | None` com `default=None`** torna o campo opcional. Se a mensagem não tiver data, ele vem `None` em vez de o modelo inventar.
   - **`Literal[...]`** limita as respostas a esses valores, como um *enum*.
2. **`with_structured_output(Pedido)`** cria um novo "modelo" que, por baixo, usa *tool calling* do Claude para forçar a resposta no formato do schema.
3. **`extrator.invoke(mensagem)`** devolve uma instância de `Pedido`, já validada pelo Pydantic. Se o modelo devolvesse `quantidade="duzentos"`, a validação falharia.
4. Repare no que o modelo **deduziu**: "aniversário" virou `ocasiao="festa"`, e "metade ninho com uva, metade tradicional" virou uma lista com 2 sabores.

**Exercícios**
1. Adicione o campo `telefone: str | None` e teste com uma mensagem que tenha e outra que não tenha telefone.
2. Crie uma classe `Avaliacao` com `sentimento: Literal["positivo", "neutro", "negativo"]` e classifique 5 avaliações usando `extrator.batch([...])`.

---

## Etapa 4: ferramentas

📚 [Tools](https://docs.langchain.com/oss/python/langchain/tools)

**Passo a passo**
1. Crie o arquivo `guia-langchain/04_ferramentas.py`.
2. Digite o código abaixo.
3. Rode:
   ```powershell
   python 04_ferramentas.py
   ```

**Pronto quando** aparecerem o nome, a descrição e os parâmetros da ferramenta, a `Chamada direta: R$ 450.00`, uma lista `tool_calls` com `'quantidade': 350, 'preco_cento': 150` e a linha final `Executei calcular_preco(...) -> R$ 525.00`.

**Conceitos**
- `@tool` transforma uma função Python em ferramenta que o modelo pode **pedir para chamar**.
- O modelo **não executa nada**: ele devolve `tool_calls` ("quero chamar X com estes argumentos"). Quem executa é o seu código.

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool

load_dotenv()


@tool
def calcular_preco(quantidade: int, preco_cento: float) -> str:
    """Calcula o preço total de uma encomenda de brigadeiros.

    Args:
        quantidade: número de brigadeiros
        preco_cento: preço de 100 brigadeiros, em reais
    """
    total = quantidade / 100 * preco_cento
    return f"R$ {total:.2f}"


print("Nome:", calcular_preco.name)
print("Descrição:", calcular_preco.description)
print("Parâmetros:", calcular_preco.args, "\n")

print("Chamada direta:", calcular_preco.invoke({"quantidade": 250, "preco_cento": 180}), "\n")

model = init_chat_model("anthropic:claude-haiku-5-5", temperature=0)
model_com_ferramentas = model.bind_tools([calcular_preco])

resposta = model_com_ferramentas.invoke("Quanto custam 350 brigadeiros se o cento é R$ 150?")
print("Pedidos de ferramenta:", resposta.tool_calls, "\n")

for chamada in resposta.tool_calls:
    resultado = calcular_preco.invoke(chamada["args"])
    print(f"Executei {chamada['name']}({chamada['args']}) -> {resultado}")
```

**O que está acontecendo**

1. **`@tool`** lê três coisas da função e monta a descrição que o modelo vai ver:
   - o **nome** da função (`calcular_preco`);
   - a **docstring**, que diz *quando* usar a ferramenta e o que é cada argumento;
   - os **type hints**, que dizem o tipo de cada argumento.

   Por isso capriche nos nomes e na docstring: é só isso que o modelo sabe sobre a ferramenta.
2. **`.name`, `.description` e `.args`** mostram exatamente o que o modelo recebe.
3. **`calcular_preco.invoke({...})`**: uma ferramenta também é uma peça com `invoke` e recebe os argumentos num dicionário. Útil para testar sem gastar chamadas ao modelo.
4. **`model.bind_tools([...])`** cria uma versão do modelo que sabe que essas ferramentas existem. Elas vão junto em toda chamada.
5. **`resposta.tool_calls`**: em vez de responder com texto, o modelo devolve uma lista de pedidos, cada um com `name`, `args` e `id`. O modelo extraiu `350` e `150` da frase sozinho.
6. **O `for` final** é você fazendo o papel de "executor": pega cada pedido, roda a função com os argumentos e vê o resultado. Num fluxo completo, você ainda devolveria esse resultado ao modelo para ele escrever a resposta final. Esse vai e volta é exatamente o que o agente da próxima etapa automatiza.

**Exercícios**
1. Pergunte "oi, tudo bem?" e veja `tool_calls` vir vazio (e `resposta.content` ter texto).
2. Remova a docstring e veja se o modelo ainda usa a ferramenta corretamente.

---

## Etapa 5: agentes

📚 [Agents](https://docs.langchain.com/oss/python/langchain/agents)

**Passo a passo**
1. Crie o arquivo `guia-langchain/05_agente.py`.
2. Digite o código abaixo.
3. Rode:
   ```powershell
   python 05_agente.py
   ```

**Pronto quando** aparecer uma sequência de blocos `Human Message` → `Ai Message` (com `Tool Calls`) → `Tool Message` → … terminando num `Ai Message` com o total de **R$ 480,00** (150 gourmet a R$ 220 o cento + 50 alcoólicos a R$ 300 o cento).

**Conceitos**
- `create_agent` monta o **ciclo do agente**: o modelo pede uma ferramenta, o agente executa, devolve o resultado ao modelo e repete até ter a resposta final.

```
pergunta ─► modelo ─► pediu ferramenta? ─sim─► executa ─► resultado volta ao modelo ─┐
               ▲                │                                                    │
               │               não                                                   │
               │                ▼                                                    │
               │          resposta final                                             │
               └─────────────────────────────────────────────────────────────────────┘
```

```python
from datetime import date

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

PRECOS_CENTO = {"tradicional": 150.0, "gourmet": 220.0, "alcoólico": 300.0}


@tool
def consultar_preco(linha: str) -> str:
    """Retorna o preço do cento de uma linha de brigadeiros.

    Args:
        linha: uma de 'tradicional', 'gourmet' ou 'alcoólico'
    """
    preco = PRECOS_CENTO.get(linha.lower())
    if preco is None:
        return f"Linha desconhecida. Opções: {', '.join(PRECOS_CENTO)}"
    return f"O cento da linha {linha} custa R$ {preco:.2f}"


@tool
def calcular_preco(quantidade: int, preco_cento: float) -> str:
    """Calcula o preço total de uma encomenda a partir do preço do cento."""
    return f"R$ {quantidade / 100 * preco_cento:.2f}"


@tool
def data_de_hoje() -> str:
    """Retorna a data de hoje."""
    return date.today().isoformat()


agente = create_agent(
    model="anthropic:claude-haiku-5-5",
    tools=[consultar_preco, calcular_preco, data_de_hoje],
    system_prompt="Você é o atendente da doceria. Use as ferramentas para não inventar preços.",
)

pergunta = "Quero 150 gourmet e 50 alcoólicos. Quanto fica no total?"
resultado = agente.invoke({"messages": [{"role": "user", "content": pergunta}]})

for msg in resultado["messages"]:
    msg.pretty_print()
```

**O que está acontecendo**

1. **`PRECOS_CENTO`** faz o papel de um banco de dados. Os valores são inventados.
2. **`consultar_preco`** trata o erro: se a linha não existir, devolve uma mensagem que **ajuda o modelo a corrigir** (lista as opções válidas) em vez de levantar exceção. Ferramentas boas devolvem erros legíveis.
3. **`data_de_hoje`** não tem argumentos. Mostra que ferramentas também servem para dar ao modelo informações que ele não tem.
4. **`create_agent(...)`**:
   - `model` aceita a mesma string `"provedor:modelo"` (ou um modelo já criado com `init_chat_model`).
   - `tools` são as ferramentas disponíveis.
   - `system_prompt` são as instruções fixas do agente.
5. **`agente.invoke({"messages": [...]})`**: a entrada é um dicionário com uma lista de mensagens. O formato `{"role": "user", "content": "..."}` é um atalho para `HumanMessage`.
6. **`resultado["messages"]`** traz **todo o ciclo**, em ordem. Com o `pretty_print()` você deve ver algo assim:
   - `Human Message`: a pergunta.
   - `Ai Message` com `tool_calls`: o modelo pede `consultar_preco("gourmet")` e `consultar_preco("alcoólico")`.
   - `Tool Message` (x2): os preços.
   - `Ai Message` com `tool_calls`: pede `calcular_preco` duas vezes.
   - `Tool Message` (x2): os totais parciais.
   - `Ai Message` final: a resposta com o total somado.

   O número exato de passos pode variar: o modelo decide.

**Exercícios**
1. Conte quantas chamadas ao modelo o agente fez (cada `Ai Message` é uma).
2. Remova `consultar_preco` da lista e veja se o agente inventa preço. Depois ajuste o `system_prompt` para ele admitir que não sabe.

---

## Etapa 6: indexação

📚 [Tutorial de RAG](https://docs.langchain.com/oss/python/langchain/rag)

Aqui você reescreve o seu `ingest.py` + `retriever.py`. A função `criar_indice()` será reaproveitada nas etapas 7 a 9.

**Passo a passo**
1. Confira que o PDF existe em `estudos/chatbot-rag/data/brigadobiel.pdf`. O código lê de lá; **não copie** o PDF para `guia-langchain`.
2. Crie o arquivo `guia-langchain/indice.py`. Ele **não tem número** de propósito: as etapas 7 a 9 fazem `from indice import criar_indice`, e o Python não aceita importar um módulo cujo nome começa com dígito (`from 06_indice import ...` dá erro de sintaxe).
3. Digite o código abaixo.
4. Rode:
   ```powershell
   python indice.py
   ```

**Pronto quando** aparecerem 4 linhas no formato `0.xxx | página N | 'trecho...'`, com algum trecho falando dos brigadeiros alcoólicos. A primeira execução pode levar alguns minutos, porque o modelo de embeddings é baixado (as próximas são bem mais rápidas).

**Conceitos**
- **Document**: objeto padrão com `page_content` (texto) e `metadata` (fonte, página…). Tudo no RAG trafega como lista de Documents.
- **Vector store**: guarda os vetores e faz a busca por similaridade. Todos têm a mesma interface, então trocar um por outro é fácil.

```
PyPDFLoader ─► RecursiveCharacterTextSplitter ─► HuggingFaceEmbeddings ─► InMemoryVectorStore
 (carregar)        (dividir: 600 / 100)             (mesmo modelo)           (guardar e buscar)
```

```python
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PASTA_DADOS = Path(__file__).parent.parent / "chatbot-rag" / "data"


def criar_indice() -> InMemoryVectorStore:
    # 1. Carregar
    documentos = []
    for pdf in sorted(PASTA_DADOS.glob("*.pdf")):
        documentos.extend(PyPDFLoader(str(pdf)).load())
    if not documentos:
        raise RuntimeError(f"Nenhum PDF encontrado em {PASTA_DADOS}")

    # 2. Dividir
    divisor = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    trechos = divisor.split_documents(documentos)

    # 3. Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        encode_kwargs={"normalize_embeddings": True},
    )

    # 4. Vector store
    return InMemoryVectorStore.from_documents(trechos, embeddings)


if __name__ == "__main__":
    indice = criar_indice()
    for doc, score in indice.similarity_search_with_score("Qual o valor dos brigadeiros alcoólicos?", k=4):
        pagina = doc.metadata.get("page", 0) + 1
        print(f"{score:.3f} | página {pagina} | {doc.page_content[:100]!r}")
```

**O que está acontecendo**

1. **`PASTA_DADOS`**: `Path(__file__)` é este arquivo; `.parent` é a pasta `guia-langchain`; o segundo `.parent` é `estudos`. Daí entra em `chatbot-rag/data`. Assim você reaproveita o PDF sem copiar, e o caminho funciona de qualquer pasta onde você rodar o script.
2. **Carregar: `PyPDFLoader(...).load()`** devolve **um Document por página**, com `metadata` contendo `source` (caminho do arquivo) e `page`. É o que você fazia com `pypdf` + o dicionário de fonte e página.
3. **Dividir: `RecursiveCharacterTextSplitter`** tenta cortar primeiro em parágrafos (`\n\n`), depois em linhas (`\n`), depois em espaços e, só em último caso, no meio da palavra. Por isso se chama "recursivo". Você fazia algo parecido cortando em espaços. O `split_documents` **copia o `metadata`** de cada página para os trechos, então cada trecho sabe de que página veio.
4. **Embeddings: `HuggingFaceEmbeddings`** usa o `sentence-transformers` por baixo, com o mesmo modelo multilíngue do seu projeto. `normalize_embeddings=True` deixa os vetores com tamanho 1, como você fazia, para que o produto escalar seja a similaridade de cosseno.
5. **`InMemoryVectorStore.from_documents(trechos, embeddings)`** gera o embedding de cada trecho e guarda tudo na memória. É o equivalente ao seu `chunks.json` + `embeddings.npy`, mas sem salvar em disco: o índice é refeito a cada execução. Para uma base pequena como a da doceria, isso leva poucos segundos.
6. **`similarity_search_with_score(pergunta, k=4)`** gera o embedding da pergunta, compara com todos os trechos e devolve os 4 melhores, com o score. É o seu `retriever.py` inteiro numa linha.
7. **`+ 1` na página**: o `PyPDFLoader` conta páginas a partir de **0**.
8. **`if __name__ == "__main__":`** faz o teste rodar só quando você executa `python indice.py`. Quando outro arquivo fizer `from indice import criar_indice`, esse bloco é ignorado.

**Exercícios**
1. Compare os scores com os do seu `teste_busca.py`. Deram iguais? Se não, por quê? (Dica: os trechos foram cortados em lugares diferentes.)
2. Teste `chunk_size=300`. O trecho dos alcoólicos sobe no ranking? Lembre do problema do `TOP_K` que você descreveu no README do chatbot-rag.
3. Troque por Chroma (`pip install langchain-chroma`) usando `persist_directory` para salvar o índice em disco.

---

## Etapa 7: RAG clássico

📚 [Retrievers](https://python.langchain.com/docs/concepts/retrievers/)

Mesmo fluxo do seu `POST /chat`: buscar sempre os top-k trechos e mandar para o modelo junto com a pergunta.

**Passo a passo**
1. Confira que o `indice.py` da etapa 6 está em `guia-langchain/`. Este arquivo depende dele.
2. Crie o arquivo `guia-langchain/07_rag_classico.py`, **na mesma pasta** do `indice.py`.
3. Digite o código abaixo.
4. Rode (de dentro de `guia-langchain`):
   ```powershell
   python 07_rag_classico.py
   ```

**Pronto quando** a primeira pergunta trouxer o preço dos alcoólicos com uma citação como `[1]` e a segunda (entrega em outra cidade) responder que não encontrou a informação, em vez de inventar.

```python
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from indice import criar_indice

load_dotenv()

indice = criar_indice()
retriever = indice.as_retriever(search_kwargs={"k": 4})


def formatar_contexto(docs) -> str:
    return "\n\n".join(
        f"[{i}] (página {d.metadata.get('page', 0) + 1}) {d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Você é o assistente da doceria Briga do Biel. Responda em português, "
     "usando SOMENTE o contexto abaixo e citando as fontes como [n]. "
     "Se a resposta não estiver no contexto, diga que não encontrou.\n\n"
     "Contexto:\n{contexto}"),
    ("human", "{pergunta}"),
])

model = init_chat_model("anthropic:claude-haiku-5-5", temperature=0)

rag_chain = (
    {"contexto": retriever | formatar_contexto, "pergunta": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

for pergunta in ["Qual o valor dos brigadeiros alcoólicos?", "Vocês entregam em outra cidade?"]:
    print("Pergunta:", pergunta)
    print("Resposta:", rag_chain.invoke(pergunta), "\n")
```

**O que está acontecendo**

1. **`from indice import criar_indice`** reaproveita a etapa 6. Funciona porque os dois arquivos estão na mesma pasta.
2. **`indice.as_retriever(search_kwargs={"k": 4})`** transforma o vector store num **retriever**: uma peça que recebe uma string e devolve uma lista de Documents. O `k=4` é o seu `TOP_K`. Por ser uma peça, ele pode entrar numa chain com `|`.
3. **`formatar_contexto`** transforma a lista de Documents num texto numerado `[1]`, `[2]`…, como no seu `llm.py`. Uma função Python comum, quando encadeada com `|`, vira uma peça automaticamente.
4. **O prompt** tem as mesmas regras do seu projeto: responder só com base no contexto, citar as fontes e admitir quando não sabe.
5. **A chain, passo a passo**, quando você chama `rag_chain.invoke("Qual o valor...?")`:
   - **O dicionário** recebe a pergunta e roda as duas entradas:
     - `"contexto"`: a pergunta vai para o `retriever`, que devolve 4 Documents, e eles vão para `formatar_contexto`, que devolve o texto numerado.
     - `"pergunta"`: o `RunnablePassthrough()` repassa a pergunta sem mudar nada.
   - O resultado `{"contexto": "...", "pergunta": "..."}` preenche o **prompt**.
   - O prompt vai para o **modelo**, e a resposta para o **parser**, que devolve o texto.
6. **A segunda pergunta** (entrega em outra cidade) serve para testar se o modelo admite quando a informação não está no PDF, em vez de inventar.

**Exercícios**
1. Compare a quantidade de código com o seu `retriever.py` + `llm.py`.
2. Devolva também os trechos usados junto com a resposta, como o `sources` da sua API. Dica: pesquise `RunnableParallel` e o método `.assign` na documentação.

---

## Etapa 8: RAG com agente

**Passo a passo**
1. Crie o arquivo `guia-langchain/08_rag_agente.py`, na mesma pasta do `indice.py`.
2. Digite o código abaixo.
3. Rode:
   ```powershell
   python 08_rag_agente.py
   ```

**Pronto quando**, entre as linhas `=====`, o "Oi, tudo bem?" for respondido direto (sem `Tool Message`) e a segunda pergunta mostrar uma chamada a `buscar_base_conhecimento`, outra a `calcular_preco` e a resposta final com **R$ 750,00**.

**Conceitos**
- A busca vira **uma ferramenta** do agente, em vez de rodar sempre.
- **Vantagens**: não busca quando não precisa ("oi, tudo bem?"), pode buscar várias vezes reformulando a consulta e combina a busca com outras ferramentas.
- **Desvantagem**: mais chamadas ao modelo, o que significa mais custo e mais demora.

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

from indice import criar_indice

load_dotenv()

indice = criar_indice()


@tool
def buscar_base_conhecimento(consulta: str) -> str:
    """Busca na base de conhecimento da doceria (cardápio, preços, contato,
    perguntas frequentes). Use termos específicos na consulta."""
    docs = indice.similarity_search(consulta, k=4)
    return "\n\n".join(
        f"(página {d.metadata.get('page', 0) + 1}) {d.page_content}" for d in docs
    )


@tool
def calcular_preco(quantidade: int, preco_cento: float) -> str:
    """Calcula o preço total de uma encomenda a partir do preço do cento."""
    return f"R$ {quantidade / 100 * preco_cento:.2f}"


agente = create_agent(
    model="anthropic:claude-haiku-5-5",
    tools=[buscar_base_conhecimento, calcular_preco],
    system_prompt=(
        "Você é o assistente da doceria Briga do Biel. Para qualquer informação "
        "sobre a doceria, consulte a base de conhecimento. Nunca invente preços."
    ),
)

for pergunta in ["Oi, tudo bem?", "Quanto ficam 250 brigadeiros alcoólicos?"]:
    print("=" * 60)
    resultado = agente.invoke({"messages": [{"role": "user", "content": pergunta}]})
    for msg in resultado["messages"]:
        msg.pretty_print()
```

**O que está acontecendo**

1. **`buscar_base_conhecimento`** é a etapa 6 embrulhada numa ferramenta. Repare na docstring: ela diz **o que existe na base** (cardápio, preços, contato, FAQ). É assim que o modelo sabe quando vale a pena buscar.
2. **A ferramenta devolve texto**, não Documents: o modelo só lê texto. Por isso os trechos são juntados numa string.
3. **Quem escreve a consulta é o modelo.** Na pergunta "quanto ficam 250 alcoólicos?", ele pode buscar "preço brigadeiro alcoólico", que é mais específico que a pergunta original. No RAG clássico, a busca usava a pergunta exatamente como o usuário escreveu.
4. **O fluxo esperado** na segunda pergunta:
   - O modelo chama `buscar_base_conhecimento("preço linha alcoólicos")`.
   - Lê o trecho com "R$ 300,00 o cento".
   - Chama `calcular_preco(250, 300)`.
   - Responde "R$ 750,00".

   O RAG clássico **não conseguiria fazer a conta com segurança**, porque não tem a calculadora.
5. **Na primeira pergunta** ("oi, tudo bem?"), o agente deve responder direto, sem buscar nada.

**Exercícios**
1. Compare as respostas das etapas 7 e 8 para as mesmas perguntas.
2. Faça uma pergunta que exija duas buscas diferentes ("qual o preço do gourmet e o telefone para encomenda?") e observe as chamadas.

---

## Etapa 9: memória de conversa

📚 [Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)

Isso resolve o item **"Histórico de conversa"** dos próximos passos do chatbot-rag.

**Passo a passo**
1. Crie o arquivo `guia-langchain/09_memoria.py`, na mesma pasta do `indice.py`.
2. Digite o código abaixo. O `langgraph` já foi instalado na etapa 0.
3. Rode:
   ```powershell
   python 09_memoria.py
   ```
4. No final, o programa pergunta se você quer conversar. Digite `s` para entrar no modo interativo (e `sair` para encerrar) ou `n` para terminar.

**Pronto quando** o `[cliente-1]` responder o preço do alcoólico na segunda pergunta (porque lembra que o assunto era o cento) e o `[cliente-2]` pedir esclarecimento para a mesma frase.

```python
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from indice import criar_indice

load_dotenv()

indice = criar_indice()


@tool
def buscar_base_conhecimento(consulta: str) -> str:
    """Busca na base de conhecimento da doceria (cardápio, preços, contato, FAQ)."""
    return "\n\n".join(d.page_content for d in indice.similarity_search(consulta, k=4))


agente = create_agent(
    model="anthropic:claude-haiku-5-5",
    tools=[buscar_base_conhecimento],
    system_prompt="Você é o assistente da doceria Briga do Biel. Consulte a base antes de responder.",
    checkpointer=InMemorySaver(),
)


def perguntar(texto: str, conversa: str) -> None:
    config = {"configurable": {"thread_id": conversa}}
    resultado = agente.invoke({"messages": [{"role": "user", "content": texto}]}, config)
    print(f"[{conversa}] Você: {texto}")
    print(f"[{conversa}] Bot: {resultado['messages'][-1].text}\n")


perguntar("Quanto custa o cento do gourmet?", conversa="cliente-1")
perguntar("E o alcoólico?", conversa="cliente-1")
perguntar("E o alcoólico?", conversa="cliente-2")

if input("Quer conversar com o bot? (s/n) ").strip().lower() == "s":
    while (texto := input("Você: ").strip()).lower() != "sair":
        perguntar(texto, conversa="terminal")
```

**O que está acontecendo**

1. **`checkpointer=InMemorySaver()`**: um *checkpointer* salva o estado do agente (a lista de mensagens) depois de cada execução. O `InMemorySaver` guarda na memória do processo, então tudo some quando o programa fecha.
2. **`config = {"configurable": {"thread_id": conversa}}`**: o `thread_id` é o "número do protocolo" da conversa. A cada `invoke` com o mesmo `thread_id`, o agente:
   - carrega as mensagens anteriores dessa thread;
   - acrescenta a nova pergunta;
   - roda o ciclo normalmente;
   - salva tudo de novo.
3. **Você só manda a mensagem nova.** Quem junta o histórico é o checkpointer. No seu chatbot-rag, isso significaria guardar e reenviar a lista de mensagens à mão.
4. **`resultado["messages"][-1]`** é a última mensagem, ou seja, a resposta final. Com memória, `resultado["messages"]` cresce a cada pergunta, porque traz a conversa inteira.
5. **O teste das três perguntas**:
   - `cliente-1`, "Quanto custa o cento do gourmet?": responde normalmente.
   - `cliente-1`, "E o alcoólico?": entende "o preço do cento do alcoólico", porque tem o histórico.
   - `cliente-2`, "E o alcoólico?": é outra thread, sem histórico. O bot não sabe do que se trata e deve pedir esclarecimento.
6. **O `while` com `:=`** (operador morsa): lê a entrada, guarda em `texto` e já compara com `"sair"`, tudo na mesma linha.

**Exercícios**
1. Use o modo interativo e faça perguntas de acompanhamento ("e esse sabor tem sem lactose?").
2. Troque por `SqliteSaver` (`pip install langgraph-checkpoint-sqlite`) e veja a memória sobreviver depois de fechar o programa.

---

## Etapa 10: LangGraph

📚 [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)

**Passo a passo**
1. Crie o arquivo `guia-langchain/10_langgraph.py`.
2. Digite o código abaixo (ele não usa o `indice.py`).
3. Rode:
   ```powershell
   python 10_langgraph.py
   ```

**Pronto quando** aparecer primeiro um texto começando com `graph TD;` (o desenho do grafo em Mermaid) e depois as 3 mensagens, cada uma com `-> categoria:` (`pedido`, `reclamação` e `dúvida`, nessa ordem) e `-> resposta:`.

**Conceitos**
- O `create_agent` é um grafo pronto. Com o LangGraph você monta o seu:
  - **Estado**: um dicionário compartilhado entre as etapas.
  - **Nós**: funções que recebem o estado e devolvem **só o que mudou**.
  - **Arestas**: a ordem dos nós. As **condicionais** escolhem o próximo nó a partir do estado.
- Use quando o fluxo tem etapas definidas: triagem e encaminhamento, aprovação humana, vários agentes especializados.

O exemplo faz a triagem das mensagens de clientes:

```
START ─► classificar ─┬─► pedido ─────┐
                      ├─► reclamacao ─┼─► END
                      └─► duvida ─────┘
```

```python
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

load_dotenv()

model = init_chat_model("anthropic:claude-haiku-5-5", temperature=0)


class Estado(TypedDict, total=False):
    mensagem: str
    categoria: str
    resposta: str


class Classificacao(BaseModel):
    categoria: Literal["pedido", "reclamação", "dúvida"]


def classificar(estado: Estado) -> Estado:
    resultado = model.with_structured_output(Classificacao).invoke(
        f"Classifique a mensagem do cliente: {estado['mensagem']}"
    )
    return {"categoria": resultado.categoria}


def tratar_pedido(estado: Estado) -> Estado:
    r = model.invoke(f"Confirme o pedido de forma simpática, em 1 frase: {estado['mensagem']}")
    return {"resposta": r.text}


def tratar_reclamacao(estado: Estado) -> Estado:
    r = model.invoke(f"Peça desculpas e ofereça ajuda, em 1 frase: {estado['mensagem']}")
    return {"resposta": r.text}


def tratar_duvida(estado: Estado) -> Estado:
    r = model.invoke(f"Responda a dúvida em 1 frase: {estado['mensagem']}")
    return {"resposta": r.text}


def rotear(estado: Estado) -> str:
    return {"pedido": "pedido", "reclamação": "reclamacao", "dúvida": "duvida"}[estado["categoria"]]


grafo = StateGraph(Estado)
grafo.add_node("classificar", classificar)
grafo.add_node("pedido", tratar_pedido)
grafo.add_node("reclamacao", tratar_reclamacao)
grafo.add_node("duvida", tratar_duvida)

grafo.add_edge(START, "classificar")
grafo.add_conditional_edges("classificar", rotear, ["pedido", "reclamacao", "duvida"])
for no in ["pedido", "reclamacao", "duvida"]:
    grafo.add_edge(no, END)

app = grafo.compile()

print(app.get_graph().draw_mermaid(), "\n")

for msg in [
    "Quero 100 brigadeiros de ninho para sexta.",
    "Meu pedido chegou com os doces amassados!",
    "Vocês têm opção sem lactose?",
]:
    saida = app.invoke({"mensagem": msg})
    print(f"{msg}\n  -> categoria: {saida['categoria']}\n  -> resposta: {saida['resposta']}\n")
```

**O que está acontecendo**

1. **`Estado`** é um `TypedDict`: um dicionário com chaves e tipos definidos. É a "ficha" que passa de nó em nó. O `total=False` deixa as chaves opcionais, porque no começo só existe `mensagem`.
2. **`Classificacao`** usa a saída estruturada da etapa 3 para o modelo escolher **exatamente** uma das três categorias, sem texto extra.
3. **Os nós são funções comuns**: recebem o estado inteiro e devolvem um dicionário **só com o que mudou**. O LangGraph junta essa atualização ao estado. Por exemplo, `classificar` devolve só `{"categoria": ...}`, e a `mensagem` continua lá.
4. **`rotear`** não é um nó: é a função da **aresta condicional**. Ela olha o estado e devolve o **nome** do próximo nó. O dicionário dentro dela traduz a categoria (com acento) para o nome do nó (sem acento).
5. **Montando o grafo**:
   - `StateGraph(Estado)` cria o grafo e diz qual é o formato do estado.
   - `add_node(nome, função)` registra cada nó.
   - `add_edge(START, "classificar")` diz que tudo começa pela classificação.
   - `add_conditional_edges("classificar", rotear, [...])` diz que, depois de classificar, quem decide o caminho é o `rotear`. A lista informa os destinos possíveis, o que ajuda a desenhar o grafo.
   - `add_edge(no, END)` diz que, depois de responder, o fluxo termina.
6. **`grafo.compile()`** valida o grafo (nós soltos, arestas para nós inexistentes) e devolve um `app` executável, que também tem `invoke`, `stream` e `batch`.
7. **`draw_mermaid()`** gera o desenho do grafo em texto Mermaid. Cole em [mermaid.live](https://mermaid.live) para ver.
8. **`app.invoke({"mensagem": msg})`** começa com o estado só com a mensagem e devolve o estado final, já com `categoria` e `resposta`.

> **Diferença para o agente:** no agente, **o modelo** decide o caminho a cada passo. No grafo, **você** define o caminho, e o modelo só atua dentro de cada nó. O grafo é mais previsível, e o agente é mais flexível.

**Exercícios**
1. Faça o nó `duvida` usar o agente de RAG da etapa 8.
2. Faça o nó `reclamacao` parar e esperar aprovação humana (pesquise `interrupt` no LangGraph).

---

## Etapa 11: LangSmith

📚 [LangSmith](https://docs.smith.langchain.com)

Não precisa de arquivo novo, só configuração.

1. Crie uma conta gratuita em [smith.langchain.com](https://smith.langchain.com) e gere uma API key (**Settings → API Keys → Create API Key**).
2. Abra o `.env` que já existe em `guia-langchain/` (o mesmo da etapa 0) e acrescente estas linhas abaixo da `ANTHROPIC_API_KEY`:

   ```text
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=sua-chave-do-langsmith
   LANGSMITH_PROJECT=guia-langchain
   ```

3. Rode a etapa 8 de novo:

   ```powershell
   python 08_rag_agente.py
   ```

4. No site, abra **Tracing Projects → guia-langchain**.

**Pronto quando** aparecer uma linha (*trace*) para cada pergunta. Clique numa delas para ver a árvore: chamadas ao modelo, a ferramenta `buscar_base_conhecimento` com os trechos devolvidos e a `calcular_preco`.

**O que está acontecendo:** com `LANGSMITH_TRACING=true`, toda peça do LangChain (modelo, retriever, ferramenta, chain, agente) envia um registro da execução para o LangSmith. Você vê cada chamada ao modelo, cada ferramenta executada, os trechos recuperados, os tokens e o tempo de cada passo. Para entender "por que o RAG não achou o preço?", é a ferramenta mais útil de todas.

---

## Projeto final

Reescreva o **chatbot-rag com LangChain**, mantendo a API FastAPI:

- [ ] Indexação com loader, splitter e Chroma, salva em disco
- [ ] `POST /chat` usando o agente da etapa 8
- [ ] Histórico por cliente (etapa 9), recebendo um `session_id` na requisição
- [ ] Resposta com `sources` (texto, página, score)
- [ ] Streaming da resposta (pesquise `stream_mode="messages"`)
- [ ] LangSmith ativo

No fim, compare as duas versões: quantidade de código, facilidade de trocar peças e quanto controle você perdeu.

---

## Cuidado com conteúdo desatualizado

O LangChain mudou muito na versão 1.0 (outubro de 2025). Se um tutorial, vídeo ou resposta de IA usar o que está à esquerda, está desatualizado:

| Antigo (não use) | Atual |
|------------------|-------|
| `LLMChain`, `ConversationChain` | `prompt \| model` ou `create_agent` |
| `initialize_agent`, `AgentExecutor` | `langchain.agents.create_agent` |
| `create_react_agent` do `langgraph.prebuilt` | `langchain.agents.create_agent` |
| `ConversationBufferMemory` | `checkpointer` + `thread_id` |
| `from langchain.llms import ...` | `init_chat_model` ou pacotes `langchain-<provedor>` |
| `RetrievalQA` | Chain de RAG (etapa 7) ou agente (etapa 8) |

---

## Problemas comuns

**`AuthenticationError` / 401**
Mesma causa do chatbot-rag: uma `ANTHROPIC_API_KEY` antiga na sessão do terminal tem prioridade sobre o `.env`.

```powershell
Remove-Item Env:ANTHROPIC_API_KEY
```

**`RuntimeError: Nenhum PDF encontrado`**
O `indice.py` lê os PDFs de `../chatbot-rag/data/`. Confira se o `brigadobiel.pdf` continua lá.

**`ModuleNotFoundError`**
O ambiente virtual não está ativo. Rode `.venv\Scripts\activate` antes do script.

**`.venv\Scripts\activate` dá erro "execution of scripts is disabled on this system"**
O PowerShell bloqueia scripts por padrão. Libere só para o seu usuário (uma vez só) e ative de novo:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**`python` não é reconhecido, ou abre a Microsoft Store**
O Python não está no PATH. Tente `py` no lugar de `python` (por exemplo, `py -m venv .venv`) ou reinstale o Python marcando **Add python.exe to PATH**.

**`python: can't open file '...\01_modelo.py': No such file or directory`**
O terminal não está na pasta `guia-langchain`, ou o arquivo foi criado em outro lugar (por exemplo, dentro do `.venv`). Rode `pwd` e `ls` para conferir e, se precisar, `cd` até a pasta certa.

**`ModuleNotFoundError: No module named 'indice'`**
Rode os scripts de dentro da pasta `guia-langchain`, onde está o `indice.py`.

**`DeprecationWarning: langchain-community is being sunset`**
É só um aviso: o `PyPDFLoader` continua funcionando. O LangChain está movendo as integrações do `langchain-community` para pacotes separados. Se quiser, siga o link da mensagem para ver o pacote substituto.

**As etapas 6 a 9 demoram para começar**
É o carregamento do modelo de embeddings. Na primeira vez ele é baixado (ou reaproveitado do cache, se o chatbot-rag já baixou).

---

## Referências

- [Documentação oficial do LangChain](https://docs.langchain.com/oss/python/langchain/overview): comece por *Quickstart*, *Models*, *Tools* e *Agents*
- [Tutorial oficial de RAG](https://docs.langchain.com/oss/python/langchain/rag)
- [Documentação do LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangChain Academy](https://academy.langchain.com): cursos gratuitos (o de LangGraph é o mais completo)
- [Integração com a Anthropic](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
