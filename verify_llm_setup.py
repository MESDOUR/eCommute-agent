from dotenv import load_dotenv
from langgraph import version as lg_version
from langchain_anthropic import ChatAnthropic
from langchain_deepseek import ChatDeepSeek
import sys

load_dotenv()


print(f"langraph versiopn: {lg_version.__version__}")


def main():

    if len(sys.argv) == 1:
        print("Nothing to do!")
        exit()

    arg = sys.argv[1]

    print(f"your argument {arg}")

    if arg in ("anthropic", "all"):
        try:
            # Anthropic LLM
            anthropic_llm = ChatAnthropic(model_name="claude-sonnet-4-6", temperature=0)  # type: ignore
            anthropic_response = anthropic_llm.invoke(
                "Say 'Setup complete' in one word"
            )
            print(f"Response from ChatAnthropic: {anthropic_response}")
        except Exception as e:
            print(str(e))
            print("Setup failed ❌")
            exit()

    if arg in ("deepseek", "all"):
        try:
            # DeepSeek LLM
            deepseek_llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
            deepseek_response = deepseek_llm.invoke("Say 'Setup Complete' in one word")
            print(f" Response from ChatDeepSeek: {deepseek_response}")
        except Exception as e:
            print(str(e))
            print("Setup failed ❌")
            exit()

    print("Setup complete ✅")


if __name__ == "__main__":
    main()
