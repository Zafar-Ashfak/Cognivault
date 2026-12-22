from app.agents.state import AgentState
from app.gateway.client import get_langchain_llm
import logfire


llm = get_langchain_llm(feature="planner")


def planner_node(state: AgentState):
    """
    Analyzes conversation history and the latest user message
    to decide whether retrieval is required.
    """

    messages = state.get("messages", [])

    if not messages:
        raise ValueError("Planner received an empty message history.")

    # Find the latest user message
    latest_user_index = next(
        (
            i for i in range(len(messages) - 1, -1, -1)
            if messages[i].get("role") == "user"
        ),
        None
    )

    if latest_user_index is None:
        raise ValueError("No user message found in conversation history.")

    user_message = messages[latest_user_index].get("content", "")

    # Build conversation history before the latest user message
    history_parts = []

    for msg in messages[:latest_user_index]:
        role = msg.get("role", "unknown").capitalize()
        content = msg.get("content", "")

        history_parts.append(f"{role}: {content}")

    history = "\n".join(history_parts) or "No previous conversation."

    prompt = f"""
You are an intelligent AI assistant planner.

Analyze the previous conversation and the latest user message.

CONVERSATION HISTORY:
{history}

LATEST USER MESSAGE:
{user_message}

YOUR TASK:

1. If the user is greeting the assistant or asking something
   that can be answered using the conversation history,
   output exactly: CONVERSATIONAL

2. If the user asks a question that requires information
   from the enterprise knowledge base or external research,
   generate a clear and focused search query.

3. Do not restrict searches to specific technical topics.
   Consider the actual subject of the user's question.

4. If the user asks a follow-up question, use the conversation
   history to understand its context before deciding.

OUTPUT RULE:
Return only CONVERSATIONAL or a refined search query.
Do not explain your decision.
"""

    with logfire.span("Planner Decision"):
        response = llm.invoke(prompt)
        decision = response.content.strip()

        logfire.info("Planner decision", decision=decision)

    # Normalize conversational classification
    if decision.upper().strip(" .\n") == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally...",
            "plan": [
                "Intent: Conversational",
                "Retrieval: Skipped"
            ]
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": [
            "Intent: Knowledge retrieval",
            f"Search term: {decision}"
        ]
    }
