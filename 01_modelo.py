from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

load_dotenv()

model = init_chat_model("anthropic:claude-haiku-5-5")

resposta = model.invoke("Explique o que é LangChain em uma frase.")
print("1)", resposta.content, "\n")