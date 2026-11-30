from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

load_dotenv()

model = init_chat_model("anthropic:claude-haiku-5-5", temperature=1)

resposta = model.invoke("Explique o que é LangChain em uma frase.")
print("1)", resposta.content, "\n")

mensagens = [
    SystemMessage("Você é um pirata simpático de uma doceria. Responda em até 2 frases."),
    HumanMessage("Vocês fazer brigadeiro para festa?")
]
resposta = model.invoke(mensagens)
print("2)", resposta.content, "\n")
print("Tokens usados:", resposta.usage_metadata, "\n")

print("3) ", end="")
for pedaco in model.stream("Conte até 5, um número por linha."):
    print(pedaco.text, end="", flush=True)
print()