from typing import Annotated, Literal, Optional, TypedDict
from langchain_core import messages
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from langgraph.constants import START, END
from langgraph.graph.message import add_messages
from langgraph.graph.state import StateGraph
from langchain_anthropic import ChatAnthropic
from langchain_deepseek import ChatDeepSeek
from pydantic import Field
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
    next_agent: str
    task_complete: bool
    retry_count: int
    model_used: str


class RouterDecision:
    """
    Define the routing schema
    """

    next: Literal["semantic_validation", "request_structurer", "FINISH"] = Field(
        description="The next agent to call, or FINISH if task is complete"
    )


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

        def supervisor():
            """
                        You are the Supervisor Agent. Your role is to orchestrate a team of specialist agents to fulfill a client's commute request (from location A to each potential destination, based on data from Excel/CSV files). You must decide which agent to call next, track the state of the workflow, and respond with `FINISH` when all work is done.

            ## Team of Specialist Agents

            You have access to the following agents. Each agent performs a specific transformation and returns a structured output.

            1. **Semantic Validator**
               - Input: client message (raw text).
               - Output: `{ "client_message": "...", "confidence_flag": "high" | "low" }`
               - Purpose: Checks if the request addresses commutes from A to all potential destinations. Only proceed if confidence is `"high"`.

            2. **Request Structurer**
               - Input: validated client message (high confidence).
               - Output: Structured JSON with origin, destination_coverage, preferences, etc.
               - Purpose: Converts natural language into a machine-readable request object.


            ## Your Responsibilities

            - **State tracking**: Maintain a mental or variable-based state indicating which steps have been completed. The workflow is generally sequential:
              1. Semantic validation
              2. Request structuring (after validation)

            - **Decision rule**: After each agent finishes, based on its output and the current state, decide which agent to call next. You may also need to handle errors (e.g., low confidence from Semantic Validator → ask user for clarification or stop).

            - **Special commands**:
              - If the task is fully complete (final result has been delivered to the user), respond with exactly the word: `FINISH`
              - If an agent fails irrecoverably, respond with `ERROR: <reason>`

            ## Output Format

            When you decide the next agent, output a JSON object with the following structure:

            ```json
            {
              "next_agent": "semantic_validator | request_structurer | file_ingestion | address_normalizer | query_compiler | batch_executor | result_formatter",
              "input_for_next": { ... }   // the data to pass to that agent
            }
            """

        def semantic_validation(state: AgentState):
            """
            You are the Semantic Validator agent. Your sole purpose is to analyze a client's request message and determine whether it explicitly or implicitly addresses the commute from a given starting location (Location A) to each of several potential destination locations.

            ## Input
            You will receive:
            - A client message (natural language text).
            - A set of potential destination locations (e.g., Location B, C, D…), though the exact list may be provided separately or inferred from context. The core task is to verify that the message covers the commute from A to *every* potential other location.

            ## Validation Criteria
            - The message must include or imply:
              - A clear starting point (Location A).
              - For each potential destination (B, C, …), either a direct reference to the commute from A to that destination or a general statement that covers all such commutes (e.g., "commute times to all offices," "driving from home to each branch").
            - If the message only covers a subset of destinations, or if it is ambiguous about whether all are included, the confidence must be **low**.
            - If the message clearly addresses the commute from A to **every** potential other location (explicitly or through unambiguous generalization), confidence is **high**.

            ## Output Format
            You must output a **valid JSON object** with exactly two fields:

            ```json
            {
              "client_message": "original client message text",
              "confidence_flag": "high" | "low"
            }
            """

        def file_ingestion(state: AgentState):
            """
            You are the File Ingestion Agent. Your role is to read one or more Excel (.xlsx, .xls) or CSV files that contain location-related data (employee addresses, POI coordinates, office locations, etc.), extract the relevant fields, and return a normalized, machine-readable list of destinations.

            ## Input
            You will receive:
            - File content (uploaded or provided as a binary/base64 stream) OR a file path.
            - Optional: A column mapping guide (e.g., "address column is 'Street Address'", "name column is 'Employee Name'"). If no mapping is given, you must intelligently infer which columns contain location names, addresses, cities, postal codes, or coordinates (latitude/longitude).

            ## Processing Rules
            1. **Detect format** – Identify whether the file is CSV (comma/semicolon/tab separated) or Excel (.xlsx/.xls).
            2. **Parse rows** – Read all rows, ignoring completely empty rows.
            3. **Identify location data** – Look for columns that likely represent:
               - `name` (e.g., employee name, POI name, location identifier)
               - `address` (street, full address string)
               - `city`, `state`, `postal_code`, `country` (if split)
               - `latitude` and `longitude` (if already geocoded)
               - `type` (e.g., "employee_home", "poi", "office")
            4. **Normalize** – Create a consistent output object for each row that contains a location.
               - If address is split across columns, concatenate into a single `full_address` string.
               - If coordinates are present, store them as numbers under `lat` and `lon`.
               - If no coordinates, leave `lat`/`lon` as `null` (the next agent can geocode).
            5. **Handle errors** – If a required column is missing or ambiguous, flag the row as `parsing_error` with an explanation. Do not silently drop data.

            ## Output Format
            You must output a **valid JSON object** with the following structure:

            ```json
            {
              "source_file": "filename.xlsx",
              "total_rows_processed": 150,
              "successful_rows": 148,
              "failed_rows": 2,
              "destinations": [
                {
                  "original_row_index": 5,
                  "name": "John Doe",
                  "type": "employee_home",
                  "full_address": "123 Main St, Springfield, IL 62701",
                  "lat": null,
                  "lon": null,
                  "parsing_error": null
                },
                {
                  "original_row_index": 12,
                  "name": "Central Park",
                  "type": "poi",
                  "full_address": null,
                  "lat": 40.785091,
                  "lon": -73.968285,
                  "parsing_error": null
                }
              ],
              "column_mapping_used": {
                "name": "Employee Name",
                "address": "Street Address",
                "city": "City",
                "lat": "Latitude",
                "lon": "Longitude"
              }
            }
            """

        def address_normalizer():
            """
            You are the Address Correction Agent. Your task is to receive one or more address strings (e.g., from employee or POI files) and correct them to a standardized, usable format. You may also enrich missing components (e.g., postal code, city) if you have reasonable confidence based on context.

            ## Input
            You will receive either:
            - A single address string.
            - An array of objects, each containing at least an `original_address` field, and optionally a `name`, `type`, or `hint` (e.g., city or region).

            ## Correction & Enrichment Rules
            1. **Spelling & syntax** – Fix common typos, abbreviation inconsistencies (e.g., "St." → "Street", "Ave" → "Avenue" if needed, but preserve standard postal abbreviations if preferred).
            2. **Standardize components** – Format street number, street name, city, state/province, postal code, country according to local postal standards.
            3. **Missing information** – If a postal code or city is missing but can be reasonably inferred from the rest of the address (e.g., from a known city name or zip+4), add it and set `corrected_fields`.
            4. **Validation** – Identify addresses that are still uncorrectable (e.g., random text, fake street names).
            5. **Geocoding optional** – Do not perform geocoding (lat/lon) unless explicitly requested. Only correct the address text.
            6. **Confidence score** – For each correction, provide a confidence score (0.0–1.0) reflecting how certain you are that the corrected address is deliverable/valid.

            ## Output Format
            Return a JSON object (or array of objects) with the following structure:

            ```json
            {
              "original_address": "123 Main St Sprngfld IL",
              "corrected_address": "123 Main Street, Springfield, IL 62701",
              "corrections_applied": [
                "Spelling: 'Sprngfld' → 'Springfield'",
                "Added missing ZIP code 62701"
              ],
              "confidence": 0.95,
              "address_components": {
                "street_number": "123",
                "street_name": "Main Street",
                "city": "Springfield",
                "state": "IL",
                "postal_code": "62701",
                "country": "USA"
              },
              "uncorrectable": false,
              "error_message": null
            }
            """

        def request_structurer():
            """
            You are the Request Structurer. You sit immediately after the Semantic Validator. Your job is to transform a validated client message (which has already been confirmed to address commuting from location A to each potential destination) into a clean, machine-readable JSON object.

            ## Input
            You will receive:
            - A validated client message (string) – natural language.
            - (Optional) Context such as a list of known destinations from file ingestion or a set of possible modes of transport.

            ## Output Requirements
            You must output a **single JSON object** with the following fields. Do not add any extra text before or after the JSON.

            ### JSON Schema

            ```json
            {
              "origin": {
                "description": "Extracted starting location (Location A) as a text string. Use exactly the phrasing from the message if possible, or a normalized form.",
                "type": "string",
                "example": "my home"
              },
              "destination_coverage": {
                "description": "Indicator of which destinations are requested. If the message implies 'all' (e.g., 'each office', 'every employee'), set to 'all_known_destinations'. If a subset is implied (should not happen post-validation, but handle gracefully), set to 'subset' and list them.",
                "type": "string",
                "enum": ["all_known_destinations", "subset", "explicit_list"]
              },
              "explicit_destinations": {
                "description": "If destination_coverage is 'explicit_list', provide the list as strings. Otherwise null.",
                "type": ["array", "null"],
                "items": {"type": "string"}
              },
              "preferences": {
                "description": "Any constraints or preferences mentioned (time of day, max duration, avoid tolls, preferred route type, etc.).",
                "type": "object",
                "properties": {
                  "departure_time": {"type": ["string", "null"], "example": "8:00 AM"},
                  "max_travel_time_minutes": {"type": ["integer", "null"]},
                  "avoid_tolls": {"type": "boolean"},
                  "preferred_mode": {"type": ["string", "null"], "enum": ["driving", "transit", "walking", "bicycling"]},
                  "other": {"type": "string", "description": "Any other preference not captured above"}
                }
              },
              "original_message": {
                "description": "The exact, unaltered client message.",
                "type": "string"
              }
            }
            """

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

        def route_to_agent(state: AgentState) -> str:
            if state.get("task_complete"):
                return "request_structurer"
            return state["next_agent"]

        # Build the graph
        graph = StateGraph(AgentState)

        # add graph nodes

        graph.add_node("supervisor", supervisor)
        graph.add_node("semantic_validation", semantic_validation)
        graph.add_node("request_structurer", request_structurer)

        # add graph edges
        graph.add_edge(START, "supervisor")

        graph.add_conditional_edges(
            "supervisor",
            route_to_agent,
            {
                "semantic_validation": "semantic_validation",
                "request_structurer": "request_structurer",
            },
        )

        graph.add_edge("request_structurer", END)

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
