# agent_orchestrator.py
import os
import asyncio
from typing import Annotated, List
from dotenv import load_dotenv

from semantic_kernel import Kernel
from semantic_kernel.functions.kernel_function_decorator import kernel_function

# Google AI service
from semantic_kernel.connectors.ai.google.google_ai import (
    GoogleAIChatCompletion,
    GoogleAIChatPromptExecutionSettings,
)

# Agent framework
from semantic_kernel.agents import ChatCompletionAgent
from semantic_kernel.agents.chat_completion.chat_completion_agent import ChatHistoryAgentThread

# Tool-calling behavior
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior


# ---------------------------
# Environment
# ---------------------------
load_dotenv()
GEMINI_KEY = os.getenv("GOOGLE_API_KEY", "YOUR_GEMINI_KEY_HERE")
MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-1.5-pro")


# ---------------------------
# Plugins (Kernel Functions)
# ---------------------------
class WeatherPlugin:
    @kernel_function(
        name="get_weather",
        description="Get current weather information for a city",
    )
    def get_weather(
        self,
        city: Annotated[str, "City name, e.g., Manila"],
    ) -> Annotated[str, "Weather summary"]:
        weather_data = {
            "Manila": "Thunderstorms, 29°C, high humidity.",
            "Cebu": "Partly cloudy, 31°C, light breeze.",
            "Singapore": "Sunny, 33°C, low humidity.",
        }
        return weather_data.get(city, "Weather data not available for this location.")


class RagPlugin:
    KB = [
        ("iNextLabs Overview", "iNextLabs is a leading technology and innovation company specializing in AI and digital transformation."),
        ("AI Services", "They offer conversational AI, enterprise automation, and generative AI solutions."),
        ("Cloud", "iNextLabs provides cloud consulting and deployment services across Azure, AWS, and GCP."),
    ]

    @kernel_function(
        name="search_kb",
        description="Return concise facts about iNextLabs. Prefer short keywords like 'iNextLabs', 'services', 'cloud'.",
    )
    def search_kb(
        self,
        query: Annotated[str, "Short keywords about iNextLabs, e.g., 'iNextLabs services'"],
        top_k: Annotated[int, "Number of results to return"] = 3,
    ) -> Annotated[List[str], "Top matching knowledge snippets"]:
        import re
        def norm(text: str) -> set:
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            stop = {"the","a","an","and","or","what","is","does","do","tell","me","about","in","of","to","for","on","with","whats","what's"}
            return {t for t in tokens if t not in stop}

        q_tokens = norm(query)
        docs = []
        for title, content in self.KB:
            doc_tokens = norm(f"{title} {content}")
            overlap = q_tokens & doc_tokens
            score = len(overlap)
            docs.append((score, f"{title}: {content}"))

        docs.sort(key=lambda x: x[0], reverse=True)
        results = [t for s, t in docs if s > 0][:top_k]
        if not results:
            if "inextlabs" in "".join(sorted(q_tokens)):
                return [self.KB[0][0] + ": " + self.KB[0][1]]
            return ["No relevant information found."]
        return results


# ---------------------------
# Build Kernel and Services
# ---------------------------
kernel = Kernel()

chat_service = GoogleAIChatCompletion(
    gemini_model_id=MODEL_ID,
    api_key=GEMINI_KEY,
    service_id="gemini",
)
kernel.add_service(chat_service)

# Register plugins so the agent can auto-invoke them
kernel.add_plugin(WeatherPlugin(), plugin_name="weather")
kernel.add_plugin(RagPlugin(), plugin_name="rag")


# ---------------------------
# Agent Definition
# ---------------------------
# 1) Build execution settings (used per call)
exec_settings = GoogleAIChatPromptExecutionSettings(
    temperature=0.2,
    top_p=0.9,
    max_output_tokens=800,
    instruction_role="developer",
)
# 2) Use auto tool-calling; keep scope tight
exec_settings.function_choice_behavior = FunctionChoiceBehavior.Auto(
    filters={"included_plugins": ["weather", "rag"]}
)

# 3) Create the agent; do NOT pass execution_settings here
agent = ChatCompletionAgent(
    kernel=kernel,
    service=chat_service,  # or service_id="gemini" if your version supports it
    name="OrchestratorAgent",
    instructions=(
        "You are an orchestrator. Use tools when needed. "
        "For company information, call rag.search_kb with short keywords like 'iNextLabs' or 'iNextLabs services'. "
        "For weather, call weather.get_weather with the city only. "
        "You may call multiple tools to answer a single user request. "
        "Cite concise facts from the tool outputs in your answer."
    ),
    plugins=[WeatherPlugin(), RagPlugin()],
    # function_choice_behavior can also be set on the agent:
    function_choice_behavior=FunctionChoiceBehavior.Auto(
        filters={"included_plugins": ["weather", "rag"]}
    ),
)

def to_text(msg) -> str:
    text = getattr(msg, "text", None)
    if text:
        return text
    items = getattr(msg, "items", None)
    if items:
        return "".join(getattr(it, "text", "") for it in items if hasattr(it, "text"))
    return str(msg)


# ---------------------------
# Conversation Thread + Run
# ---------------------------
async def main():
    thread = ChatHistoryAgentThread()

    user_msg = "Tell me what iNextLabs does and what's the weather in Manila?"
    print("\n[User]\n" + user_msg)

    # Pass execution_settings per call
    response = await agent.get_response(messages=user_msg, thread=thread, execution_settings=exec_settings)
    print("\n[Agent]\n" + to_text(response.content))

    followup = "Summarize in 1 sentence."
    print("\n[User]\n" + followup)
    response2 = await agent.get_response(messages=followup, thread=thread, execution_settings=exec_settings)
    print("\n[Agent]\n" + to_text(response2.content))


if __name__ == "__main__":
    asyncio.run(main())
