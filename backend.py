import os 
import json
import re
import certifi
from dotenv import load_dotenv

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import TypedDict, Annotated
import operator
import uuid

import psycopg
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq
from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")


# =========================
# LLM
# =========================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY
)


# =========================
# State
# =========================

class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int
    user_profile: str
    intent: str


# =========================
# Memory / Profile Agent
# =========================

NAME_RE = re.compile(
    r"\b(?:my name is|my name's|my name|please call me|call me)\s+([A-Za-z][A-Za-z'\- ]{0,40})",
    re.IGNORECASE,
)

MEMORY_TRIGGERS = (
    "my name",
    "who am i",
    "whoami",
    "what is my name",
    "what's my name",
    "do you remember",
    "remember me",
    "my previous",
    "what did i",
    "what was my",
    "my details",
    "my profile",
    "my preference",
    "last trip",
    "earlier",
)

TRIP_TRIGGERS = (
    "trip",
    "itinerary",
    "plan ",
    "hotel",
    "flight",
    "book",
    "visit",
    "tour",
    "holiday",
    "vacation",
    "destination",
    "day",
    "week",
    "budget",
)


def profile_agent(state: TravelState):
    """
    Extract durable facts about the user from the full conversation history
    (which the checkpointer has persisted in Postgres) and store them in
    state['user_profile'] so later turns can recall them.
    """
    messages = state.get("messages", [])
    existing = state.get("user_profile", "") or ""

    lines = [l for l in existing.splitlines() if l.strip()]
    seen = {l.split(":")[0].strip().lower() for l in lines}

    for message in messages:
        if getattr(message, "type", "") != "human":
            continue
        content = str(getattr(message, "content", ""))
        match = NAME_RE.search(content)
        if not match:
            continue
        name = match.group(1).strip().strip(".,!?")
        if name:
            name = name[0].upper() + name[1:]
        if name and "name" not in seen:
            lines.append(f"name: {name}")
            seen.add("name")

    user_query = state.get("user_query", "").lower()
    is_memory_question = any(t in user_query for t in MEMORY_TRIGGERS) and not any(
        t in user_query for t in TRIP_TRIGGERS
    )

    return {
        "user_profile": "\n".join(lines),
        "intent": "memory" if is_memory_question else "trip",
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def history_to_text(messages, limit=20):
    """Render the persisted conversation into a compact transcript for prompts."""
    lines = []
    for message in messages[-limit:]:
        role = "User" if getattr(message, "type", "") == "human" else "Assistant"
        content = str(getattr(message, "content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:600]}")
    return "\n".join(lines)


def memory_answer_agent(state: TravelState):
    """Answer questions about the user / earlier turns from persisted memory."""
    messages = state.get("messages", [])
    transcript = history_to_text(messages)
    profile = state.get("user_profile", "") or "(nothing known yet)"

    prompt = f"""
Answer the user's question using the conversation history and known user details.

Known user details:
{profile}

Conversation history:
{transcript}

Question: {state.get('user_query', '')}

Reply in 1-3 sentences, directly. Use the user's name if it is known.
"""

    response = llm.invoke([
        SystemMessage(content="You are a helpful travel assistant with long-term memory of the user."),
        HumanMessage(content=prompt),
    ])

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Flight Agent
# =========================

def flight_agent(state: TravelState):
    query = state["user_query"]
    flight_data = search_flights(query)

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content="Flight results fetched.")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }



# =========================
# Hotel Agent
# =========================

def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"
    hotel_results = tavily_search(query)

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information fetched.")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1
    }




# =========================
# Itinerary Agent
# =========================

def itinerary_agent(state: TravelState):
    prompt = f"""
Create a complete travel itinerary.

User Query:
{state['user_query']}

Known user details (from earlier turns):
{state.get('user_profile', '') or '(none yet)'}

Conversation so far:
{history_to_text(state.get('messages', []))}

Flight Results:
{state['flight_results']}

Hotel Results:
{state['hotel_results']}

Make the itinerary practical, budget-aware, and easy to follow.
Stay consistent with anything the user already told you in this conversation.
"""

    response = llm.invoke([
        SystemMessage(content="You are an expert travel planner."),
        HumanMessage(content=prompt)
    ])

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }



# =========================
# Final Response Agent
# =========================

def final_agent(state: TravelState):
    final_prompt = f"""
Generate the final travel response for the user.

Known user details (from earlier turns):
{state.get('user_profile', '') or '(none yet)'}

Conversation so far:
{history_to_text(state.get('messages', []))}

User Request:
{state['user_query']}

Flights:
{state['flight_results']}

Hotels:
{state['hotel_results']}

Itinerary:
{state['itinerary']}

Format the final answer beautifully using these sections:

1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Day-by-Day Itinerary
5. Estimated Budget
6. Final Recommendations

Important:
- Be clear and practical.
- Mention that live flight API may not provide ticket prices if pricing is unavailable.
- Keep the response useful for real travel planning.
"""

    response = llm.invoke([
        SystemMessage(content="You are a professional AI travel booking assistant."),
        HumanMessage(content=final_prompt)
    ])

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1
    }


# =========================
# Build Graph
# =========================

graph = StateGraph(TravelState)

graph.add_node("profile_agent", profile_agent)
graph.add_node("memory_answer_agent", memory_answer_agent)
graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

# graph.add_edge(START, "flight_agent")
# graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge(START, "profile_agent")


def route_after_profile(state: TravelState):
    """Questions about the user / memory skip the trip-planning agents."""
    if state.get("intent") == "memory":
        return "memory_answer_agent"
    return "hotel_agent"


graph.add_conditional_edges(
    "profile_agent",
    route_after_profile,
    {
        "memory_answer_agent": "memory_answer_agent",
        "hotel_agent": "hotel_agent",
    },
)

graph.add_edge("memory_answer_agent", END)
graph.add_edge("hotel_agent", "flight_agent")
graph.add_edge("flight_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)


# =========================
# PostgreSQL Checkpointer
# =========================
DATABASE_URL = get_database_url()

_conn = psycopg.connect(
    DATABASE_URL,
    autocommit=True,
    row_factory=dict_row
)

checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)



# =========================
# Function for FastAPI
# =========================

def run_travel_agent(user_input: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = travel_graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "itinerary": "",
            "llm_calls": 0
        },
        config=config
    )

    final_answer = result["messages"][-1].content

    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }
