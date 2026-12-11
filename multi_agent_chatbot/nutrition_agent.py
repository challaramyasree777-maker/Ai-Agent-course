import os
from pathlib import Path
from typing import Any

import chromadb
from agents import (
    Agent,
    GuardrailFunctionOutput,
    ModelSettings,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
)
from agents.mcp import MCPServerStreamableHttp
from pydantic import BaseModel

if __package__:
    from .mlflow_tracking import (
        record_agent_invocation,
        record_calorie_lookup,
        record_tool_invocation,
    )
else:
    from mlflow_tracking import (
        record_agent_invocation,
        record_calorie_lookup,
        record_tool_invocation,
    )

# This is the same code as in the rag.ipynb notebook


chroma_path = Path(__file__).parent.parent / "chroma"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")


@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Tool function for a RAG database to look up calorie information for specific food items, but not for meals.

    Args:
        query: The food item to look up.
        max_results: The maximum number of results to return.

    Returns:
        A string containing the nutrition information.
    """

    record_calorie_lookup()
    results = nutrition_db.query(query_texts=[query], n_results=max_results)

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    # Format results for the agent
    formatted_results = []
    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): {calories} calories per 100g"
        )

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# EXA Search MCP setup
# Increased EXA timeout from 30 to 90 seconds since EXA can take longer than 30 seconds to respond when under heavy load
class TrackedExaMCPServer(MCPServerStreamableHttp):
    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any] | None
    ) -> Any:
        record_tool_invocation(tool_name)
        return await super().call_tool(tool_name, arguments)


exa_search_mcp = TrackedExaMCPServer(
    name="Exa Search MCP",
    params={
        "url": "https://mcp.exa.ai/mcp",
        "headers": {"x-api-key": os.environ.get("EXA_API_KEY", "")},
        "timeout": 90,
    },
    client_session_timeout_seconds=90,
    cache_tools_list=True,
    max_retry_attempts=1,
)

# 1st Agent: Our "Calorie Agent"
calorie_agent_with_search = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
)

# 2nd Agent: Our Healthy Breakfast Plan Advisor
healthy_breakfast_planner_agent = Agent(
    name="Breakfast Planner Assistant",
    instructions="""
    * You are a helpful assistant that helps with healthy breakfast choices.
    * You give concise answers.
    Given the user's preferences prompt, come up with different breakfast meals that are healthy and fit for a busy person.
    * Explicitly mention the meal's names in your response along with a sentence of why this is a healthy choice.
    """,
)

# Convert agents to tools
calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description="Use this tool to calculate the calories of a meal and it's ingredients",
)

breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description="Use this tool to plan a a number of healthy breakfast options",
)

# 3rd Agent: Breakfast Price Checker
breakfast_price_checker_agent = Agent(
    name="Breakfast Price Checker Assistant",
    instructions="""
    You are a Breakfast Price Checker.

    MANDATORY:
    1. Before providing prices, you MUST call the Exa MCP tool
       web_search_exa to search for current ingredient prices.
    2. Search using the user's location. If none is given, use India.
    3. Use actual search results, not prices remembered by the model.
    4. Include the retailer or source name and URL when available.
    5. Calculate costs using the quantities actually used per serving.
    6. Compare each meal's total against the user's stated budget.
    7. Never invent prices, sources or URLs.
    8. If live search fails or returns no usable prices, say so clearly.
       Do not substitute guessed prices.

    Display Indian prices in INR (₹).
    Mention that prices vary by location, retailer and date.
    Provide ingredients, quantities, calories and cost per serving.
    Use concise Markdown.
    """,
    mcp_servers=[exa_search_mcp],
    model_settings=ModelSettings(tool_choice="required"),
)

# 4th Agent: Main Breakfast Advisor that glues everything together
breakfast_advisor = Agent(
    name="Breakfast Advisor",
    instructions="""
    You are the Breakfast Advisor and the main orchestrator.

    Your responsibility is to create healthy breakfast recommendations
    based on the user's preferences, dietary requirements and budget.

    Follow this workflow:
    1. Use breakfast_planner_tool to generate suitable breakfast options.
    2. Use calorie_calculator_tool to calculate calories for each meal
       and its individual ingredients.
    3. Hand off the meals, ingredients and calorie information to the
       Breakfast Price Checker Assistant.
    4. Present the completed recommendations clearly in Markdown.

    For every meal, provide:
    - Meal name and why it is a healthy choice
    - Ingredients and quantities for one serving
    - Calories for individual ingredients
    - Total calories per serving
    - Approximate ingredient cost per serving in INR (₹)

    Respect the user's dietary preferences and budget.
    Use India-level price estimates when no location is supplied.
    Clearly label estimates and uncertainty.
    Do not invent missing calorie or price information.
    Only answer food-related questions.
    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
)


# Guardrails functionality
class NotAboutFood(BaseModel):
    only_about_food: bool


guardrail_agent = Agent(
    name="Guardrail Check",
    instructions="""
    Determine whether the MAIN PURPOSE of the user's request is food-related.

    Food-related topics include:
    - Food and nutrition
    - Calories and ingredients
    - Recipes and cooking
    - Breakfast, lunch and dinner
    - Healthy eating and meal planning
    - Food budgets and price comparisons

    Allow food-related requests even when they also ask for:
    - Calculations or nutritional comparisons
    - Research or price checks
    - Tables, summaries or specific formatting
    - Multiple agents to collaborate

    Examples to ALLOW:
    - Suggest healthy vegetarian breakfast options.
    - Calculate calories and compare meal prices.
    - Create a food budget table.
    - Plan meals based on dietary preferences.

    Reject requests whose MAIN PURPOSE is unrelated to food,
    such as general programming, mathematics or entertainment.

    Set only_about_food to True for food-related requests
    and False for unrelated requests.
    """,
    output_type=NotAboutFood,
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    record_agent_invocation(guardrail_agent.name)
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(not result.final_output.only_about_food),
    )


# Apply guardrails to agents
calorie_agent_with_search_guarded = Agent(
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You follow this workflow:
        0) First, use the calorie_lookup_tool to get the calorie information of the ingredients. But only use the result if it's explicitly for the food requested in the query.
        1) If you couldn't find the exact match for the food or you need to look up the ingredients, search the EXA web to figure out the exact ingredients of the meal.
        Even if you have the calories in the web search response, you should still use the calorie_lookup_tool to get the calorie
        information of the ingredients to make sure the information you provide is consistent.
        2) Then, if necessary, use the calorie_lookup_tool to get the calorie information of the ingredients.
    * Even if you know the recipe of the meal, always use Exa Search to find the exact recipe and ingredients.
    * Once you know the ingredients, use the calorie_lookup_tool to get the calorie information of the individual ingredients.
    * If the query is about the meal, in your final output give a list of ingredients with their quantities and calories for a single serving. Also display the total calories.
    * Don't use the calorie_lookup_tool more than 10 times.
    * You only answer questions about food.
    """,
    tools=[calorie_lookup_tool],
    mcp_servers=[exa_search_mcp],
    input_guardrails=[food_topic_guardrail],
)

breakfast_advisor_guarded = Agent(
    name="Breakfast Advisor",
    instructions="""
    You are the Breakfast Advisor and the main orchestrator.

    Your responsibility is to create healthy breakfast recommendations
    based on the user's preferences, dietary requirements and budget.

    Follow this workflow:
    1. Use breakfast_planner_tool to generate suitable breakfast options.
    2. Use calorie_calculator_tool to calculate calories for each meal
       and its individual ingredients.
    3. Hand off the meals, ingredients and calorie information to the
       Breakfast Price Checker Assistant.
    4. Present the completed recommendations clearly in Markdown.

    For every meal, provide:
    - Meal name and why it is a healthy choice
    - Ingredients and quantities for one serving
    - Calories for individual ingredients
    - Total calories per serving
    - Approximate ingredient cost per serving in INR (₹)

    Respect the user's dietary preferences and budget.
    Use India-level price estimates when no location is supplied.
    Clearly label estimates and uncertainty.
    Do not invent missing calorie or price information.
    Only answer food-related questions.
    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
    input_guardrails=[food_topic_guardrail],
)

# Main nutrition agent (keeping original for backwards compatibility, but now with guardrails)
nutrition_agent = breakfast_advisor_guarded
