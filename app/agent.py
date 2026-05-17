from typing import Annotated, Optional, TypedDict
from langchain_core import messages
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from langgraph.constants import START, END
from langgraph.graph.message import add_messages
from langgraph.graph.state import StateGraph
from langchain_anthropic import ChatAnthropic
from langchain_deepseek import ChatDeepSeek
from pydantic_core.core_schema import model_field
from langsmith import traceable

from app.config import get_settings


class AgentState(TypedDict):
    """
    State for the production agent.
    Uses Annotated with add_messages reducer for message accummulation.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str


class Agent:
    """
    Langraph agent with:
    - Retry on failure (model fallback)
    - graceful error handling
    - langsmith tracing
    """

    def __init__(self):

        settings = get_settings()

        # set primary llm
        self.primary_llm = ChatAnthropic(
            model_name=settings.primary_model,
            temperature=0,
            timeout=30,
            max_retries=0,
            api_key=settings.anthropic_api_key,
        )  # type: ignore

        # set fallback llm
        self.fallback_llm = self.primary_llm

        self.max_retires = settings.max_retries
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph state machine."""

        def process_message(state: AgentState) -> dict:
            """Try to process the message with primary model."""
            try:
                response = self.primary_llm.invoke(state["messages"])
                return {
                    "messages": [response],
                    "error": None,
                    "model_used": "primary",
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "retry_count": state["retry_count"] + 1,
                    "used_model": "",
                }

        def try_fallback(state: AgentState) -> dict:
            """Try to process the message with fallback model."""

            response = self.fallback_llm.invoke(state["messages"])
            try:
                return {
                    "messages": [response],
                    "error": None,
                    "model_used": "fallback",
                }
            except Exception as e:
                return {"error": str(e), "model_used": ""}

        def handle_error(state: AgentState) -> dict:
            """Return a graceful error message."""
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I'm sorry, I'm having trouble processing your request"
                            "right now? Please try again in moment."
                        )
                    )
                ],
                "model_used": "error_handler",
            }

        def router_after_process(state: AgentState) -> str:
            """Decide what to do after a primary model attempt."""
            if state["error"] is None:
                return "done"
            elif state["retry_count"] < self.max_retires:
                return "fallback"
            else:
                return "error"

        def router_after_fallback(state: AgentState) -> str:
            """Decide what to do after fallback attempt."""
            if state["error"] is None:
                return "done"
            else:
                return "error"

        # Build the graph
        graph = StateGraph(AgentState)

        # add graph nodes

        graph.add_node("process", process_message)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)

        # add graph edges
        graph.add_edge(START, "process")
        graph.add_conditional_edges(
            "process",
            router_after_process,
            {"done": END, "fallback": "fallback", "error": "error"},
        )
        graph.add_conditional_edges(
            "fallback", router_after_fallback, {"done": END, "error": "error"}
        )
        graph.add_edge("error", END)

        return graph.compile()

    @traceable(name="ecommute_agent_invoke")
    def invoke(self, message: str) -> dict:
        """Invoke the agent with a user message.
        Returns: {"response": str, "model_used": str, "error": str | None}
        """
        result = self.graph.invoke(
            {
                "messages": [HumanMessage(content=message)],
                "error": None,
                "retry_count": 0,
                "model_used": "",
            }
        )

        return {
            "response": result["messages"][-1].content,
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error"),
        }
