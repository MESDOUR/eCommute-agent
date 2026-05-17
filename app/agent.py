from typing import Annotated, Optional, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage

from langgraph.constants import START, END
from langgraph.graph.message import add_messages
from langgraph.graph.state import StateGraph
from langchain_anthropic import ChatAnthropic
from langchain_deepseek import ChatDeepSeek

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
        primary_llm = ChatAnthropic(model_name=settings.primary_model, temperature=0)  # type: ignore

        # set fallback llm
        fallback_llm = ChatDeepSeek(model=settings.fallback_model, temperature=0)

        self.max_retires = settings.max_retries
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph state machine."""

        def process_message(state: AgentState) -> dict:
            """Try to process the message with primary model."""
            try:
                return {
                    "messages": [
                        "Hello, I am eCommute agent AI",
                    ],
                    "error": None,
                    "model_used": "error_handler",
                }
            except Exception as e:
                return {"error": str(e)}

        def try_fallback(state: AgentState) -> dict:
            """Try to process the message with fallback model."""
            try:
                return {
                    "messages": [
                        "Hello, I am eCommute agent AI",
                    ],
                    "error": None,
                    "model_used": "error_handler",
                }
            except Exception as e:
                return {"error": str(e)}

        def handle_error(state: AgentState) -> dict:
            """Return a graceful error message."""
            return {
                "messages": [
                    "I am sorry, I faced a trouble when processing your request"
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

    # traceable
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
            "response": result["messages"][-1],
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error"),
        }
