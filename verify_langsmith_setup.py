from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable
from langsmith.run_trees import RunTree
from dotenv import load_dotenv

from app.config import get_settings

load_dotenv()


@traceable(name="verify_langsmith_setup")
def basic_tracing():

    settings = get_settings()

    print("Start verifying langsmith setup...")

    llm = ChatAnthropic(model_name=settings.primary_model, temperature=0)  # type: ignore

    prompt = ChatPromptTemplate.from_template("Explain {topic} in one sentence")

    chain = prompt | llm | StrOutputParser()
    chain.invoke({"topic": "machine learning"})

    print("Setup complete ✅")


if __name__ == "__main__":
    basic_tracing()
