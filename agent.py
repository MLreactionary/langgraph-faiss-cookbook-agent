from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool


# -----------------------------
# Config
# -----------------------------

INDEX_PATH = "faiss_index"
CHAT_MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"


# -----------------------------
# LangGraph state
# -----------------------------

class ChefState(TypedDict):
    user_input: str
    parsed_request: dict[str, Any]
    search_query: str
    retrieved_chunks: list[dict[str, Any]]
    recipe_candidates: list[dict[str, Any]]
    ranked_candidates: list[dict[str, Any]]
    selected_recipe: dict[str, Any]
    route: str
    final_answer: str
    tool_trace: list[str]


# -----------------------------
# Models and FAISS
# -----------------------------

llm = ChatOllama(
    model=CHAT_MODEL,
    temperature=0.2,
)

llm_json = ChatOllama(
    model=CHAT_MODEL,
    temperature=0,
    format="json",
)

embeddings = OllamaEmbeddings(model=EMBED_MODEL)


def load_vector_db():
    if not Path(INDEX_PATH).exists():
        raise FileNotFoundError(
            "FAISS index not found. Run `python build_index.py` first."
        )

    return FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )


vector_db = load_vector_db()


# -----------------------------
# Helper functions
# -----------------------------

def extract_json_value(text: str) -> Any | None:
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    candidates = []

    if "[" in text and "]" in text:
        candidates.append(text[text.find("["): text.rfind("]") + 1])

    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"): text.rfind("}") + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    return None


def clean_ingredient(item: str) -> str:
    item = str(item).lower().strip()

    item = re.sub(
        r"\b(cooked|boiled|fried|fresh|plain|raw|some|little|chopped|sliced|diced|large|small|medium)\b",
        "",
        item,
    )
    item = re.sub(r"[^a-z\s]", "", item)
    item = re.sub(r"\s+", " ", item).strip()

    synonyms = {
        "eggs": "egg",
        "yoghurt": "yogurt",
        "curd": "yogurt",
        "tomatoes": "tomato",
        "onions": "onion",
        "potatoes": "potato",
        "chick pea": "chickpeas",
        "chick peas": "chickpeas",
        "garbanzo": "chickpeas",
        "garbanzo beans": "chickpeas",
        "roti": "tortilla",
        "chapati": "tortilla",
        "wrap": "tortilla",
    }

    return synonyms.get(item, item)


def split_ingredients(text: str) -> list[str]:
    text = str(text).lower()
    text = text.replace(" and ", ", ")
    parts = [clean_ingredient(x) for x in text.split(",")]
    return [x for x in parts if x]


def ingredient_match(recipe_ing: str, user_ing: str) -> bool:
    recipe_ing = clean_ingredient(recipe_ing)
    user_ing = clean_ingredient(user_ing)

    if not recipe_ing or not user_ing:
        return False

    return (
        recipe_ing == user_ing
        or recipe_ing in user_ing
        or user_ing in recipe_ing
    )


def extract_source(chunk_text: str) -> str:
    match = re.search(r"Source book:\s*(.*)", chunk_text)
    return match.group(1).strip() if match else "unknown cookbook"


def fallback_parse(user_input: str) -> dict[str, Any]:
    lower = user_input.lower()

    if any(
        x in lower
        for x in [
            "shopping",
            "grocery",
            "buy",
            "missing ingredient",
            "missing ingredients",
            "what should i buy",
        ]
    ):
        task_type = "shopping"

    elif any(
        x in lower
        for x in [
            "calorie",
            "calories",
            "macro",
            "macros",
            "nutrition",
            "estimate protein",
            "estimate calories",
            "protein grams",
            "how much protein",
        ]
    ):
        task_type = "nutrition"

    else:
        task_type = "recipe"

    ingredients = []
    match = re.search(r"i have (.*?)(?:\.|$)", lower)

    if match:
        raw = match.group(1)
        raw = raw.replace(" and ", ", ")
        ingredients = [
            clean_ingredient(x)
            for x in raw.split(",")
            if clean_ingredient(x)
        ]

    preferences = []

    for pref in [
        "quick",
        "high protein",
        "vegetarian",
        "non-vegetarian",
        "cheap",
        "healthy",
    ]:
        if pref in lower:
            preferences.append(pref)

    return {
        "available_ingredients": ingredients,
        "preferences": preferences,
        "task_type": task_type,
        "question": user_input,
    }


def initial_state(user_input: str) -> ChefState:
    return {
        "user_input": user_input,
        "parsed_request": {},
        "search_query": "",
        "retrieved_chunks": [],
        "recipe_candidates": [],
        "ranked_candidates": [],
        "selected_recipe": {},
        "route": "",
        "final_answer": "",
        "tool_trace": [],
    }


# -----------------------------
# Tools
# -----------------------------

@tool
def search_cookbook_tool(query: str, k: int = 6) -> str:
    """
    Search the FAISS cookbook database and return relevant cookbook passages.
    """
    docs = vector_db.similarity_search(query, k=k)

    results = []

    for i, doc in enumerate(docs, start=1):
        chunk_text = doc.page_content

        results.append(
            {
                "rank": i,
                "source": extract_source(chunk_text),
                "chunk_text": chunk_text,
            }
        )

    return json.dumps(results, indent=2)


@tool
def rank_recipe_candidates_tool(
    available_ingredients_json: str,
    preferences_json: str,
    recipe_candidates_json: str,
) -> str:
    """
    Rank structured recipe candidates by ingredient overlap, missing ingredients,
    user preferences, and how many user ingredients are actually used.
    """
    pantry_items = {
        "salt",
        "pepper",
        "water",
        "oil",
        "butter",
        "spice",
        "spices",
        "sugar",
        "vinegar",
        "flour",
        "milk",
    }

    important_food_terms = {
        "chicken",
        "egg",
        "rice",
        "onion",
        "yogurt",
        "tomato",
        "potato",
        "fish",
        "meat",
        "beef",
        "mutton",
        "cheese",
        "beans",
        "lentils",
        "chickpeas",
        "bread",
        "pasta",
        "paneer",
    }

    implied_terms = {
        "omelet": ["egg"],
        "omelette": ["egg"],
        "sandwich": ["bread"],
        "toast": ["bread"],
        "pudding": ["milk"],
        "curry": ["spices"],
        "soup": ["water"],
    }

    try:
        available_ingredients = json.loads(available_ingredients_json)
    except json.JSONDecodeError:
        available_ingredients = []

    try:
        preferences = json.loads(preferences_json)
    except json.JSONDecodeError:
        preferences = []

    try:
        candidates = json.loads(recipe_candidates_json)
    except json.JSONDecodeError:
        candidates = []

    available = [clean_ingredient(x) for x in available_ingredients]
    available = [x for x in available if x]

    preferences_text = " ".join(preferences).lower()

    ranked = []

    for candidate in candidates:
        recipe_name = candidate.get("recipe_name", "Unnamed recipe")
        ingredients = candidate.get("ingredients", [])
        instructions = candidate.get("instructions", [])
        source = candidate.get("source", "unknown cookbook")
        evidence = candidate.get("cookbook_evidence", "")

        cleaned_recipe_ingredients = [
            clean_ingredient(x)
            for x in ingredients
            if clean_ingredient(x)
        ]

        recipe_name_lower = recipe_name.lower()

        # Add obvious ingredients implied by recipe names.
        # Example: "chicken omelet" should include both chicken and egg.
        for term in important_food_terms:
            if term in recipe_name_lower and term not in cleaned_recipe_ingredients:
                cleaned_recipe_ingredients.append(term)

        for trigger, implied_items in implied_terms.items():
            if trigger in recipe_name_lower:
                for item in implied_items:
                    if item not in cleaned_recipe_ingredients:
                        cleaned_recipe_ingredients.append(item)

        cleaned_recipe_ingredients = sorted(set(cleaned_recipe_ingredients))

        used = []
        missing_key = []
        missing_pantry = []

        for recipe_ing in cleaned_recipe_ingredients:
            matched = any(
                ingredient_match(recipe_ing, user_ing)
                for user_ing in available
            )

            if matched:
                used.append(recipe_ing)
            elif recipe_ing in pantry_items:
                missing_pantry.append(recipe_ing)
            else:
                missing_key.append(recipe_ing)

        used = sorted(set(used))
        missing_key = sorted(set(missing_key))
        missing_pantry = sorted(set(missing_pantry))

        non_pantry_ingredients = [
            x for x in cleaned_recipe_ingredients
            if x not in pantry_items
        ]

        recipe_coverage_score = len(used) / max(1, len(non_pantry_ingredients))
        user_ingredient_usage_score = len(used) / max(1, len(available))

        preference_bonus = 0.0

        combined_text = (
            f"{recipe_name} {evidence} {' '.join(instructions)} "
            f"{' '.join(cleaned_recipe_ingredients)}"
        ).lower()

        if "quick" in preferences_text:
            quick_terms = [
                "fried",
                "scrambled",
                "omelet",
                "omelette",
                "toast",
                "sandwich",
                "simple",
                "quick",
            ]

            if any(term in combined_text for term in quick_terms):
                preference_bonus += 0.08

        if "high protein" in preferences_text:
            protein_terms = [
                "chicken",
                "egg",
                "fish",
                "meat",
                "beans",
                "lentils",
                "cheese",
                "yogurt",
                "paneer",
                "milk",
            ]

            if any(term in combined_text for term in protein_terms):
                preference_bonus += 0.15

        final_score = (
            0.55 * recipe_coverage_score
            + 0.35 * user_ingredient_usage_score
            + preference_bonus
            - 0.12 * len(missing_key)
        )

        ranked.append(
            {
                "recipe_name": recipe_name,
                "source": source,
                "ingredients": cleaned_recipe_ingredients,
                "used_ingredients": used,
                "missing_key_ingredients": missing_key,
                "missing_pantry_or_basic_items": missing_pantry,
                "instructions": instructions,
                "cookbook_evidence": evidence,
                "match_score": round(recipe_coverage_score, 2),
                "user_ingredient_usage_score": round(user_ingredient_usage_score, 2),
                "final_score": round(final_score, 2),
            }
        )

    ranked.sort(
        key=lambda x: (
            len(x["missing_key_ingredients"]),
            -len(x["used_ingredients"]),
            -x["final_score"],
            -x["match_score"],
        )
    )

    return json.dumps(ranked, indent=2)


@tool
def shopping_list_tool(selected_recipe_json: str) -> str:
    """
    Create a shopping list from the selected recipe.
    """
    try:
        selected = json.loads(selected_recipe_json)
    except json.JSONDecodeError:
        selected = {}

    result = {
        "recipe_name": selected.get("recipe_name", "Selected recipe"),
        "already_have": selected.get("used_ingredients", []),
        "must_buy": selected.get("missing_key_ingredients", []),
        "pantry_check": selected.get("missing_pantry_or_basic_items", []),
        "optional_upgrades": [
            "fresh herbs",
            "lemon",
            "extra vegetables",
            "hot sauce",
        ],
    }

    return json.dumps(result, indent=2)


@tool
def nutrition_estimator_tool(selected_recipe_json: str) -> str:
    """
    Give a rough nutrition estimate using simple ingredient-level estimates.
    """
    try:
        selected = json.loads(selected_recipe_json)
    except json.JSONDecodeError:
        selected = {}

    ingredients = set(
        selected.get("used_ingredients", []) + selected.get("ingredients", [])
    )

    estimates = {
        "chicken": {"calories": 250, "protein": 35},
        "egg": {"calories": 70, "protein": 6},
        "rice": {"calories": 200, "protein": 4},
        "yogurt": {"calories": 100, "protein": 8},
        "paneer": {"calories": 260, "protein": 18},
        "chickpeas": {"calories": 210, "protein": 11},
        "lentils": {"calories": 180, "protein": 12},
        "beans": {"calories": 190, "protein": 12},
        "fish": {"calories": 180, "protein": 28},
        "cheese": {"calories": 110, "protein": 7},
        "pasta": {"calories": 220, "protein": 8},
        "bread": {"calories": 160, "protein": 5},
        "potato": {"calories": 160, "protein": 4},
        "butter": {"calories": 100, "protein": 0},
        "oil": {"calories": 120, "protein": 0},
        "milk": {"calories": 120, "protein": 8},
    }

    total_calories = 0
    total_protein = 0
    counted = []

    for ingredient in ingredients:
        cleaned = clean_ingredient(ingredient)

        if cleaned in estimates:
            total_calories += estimates[cleaned]["calories"]
            total_protein += estimates[cleaned]["protein"]
            counted.append(cleaned)

    if not counted:
        return (
            "Rough nutrition estimate is hard because the main measurable ingredients "
            "were not recognized clearly."
        )

    return (
        f"Recipe: {selected.get('recipe_name', 'Selected recipe')}\n"
        f"Approximate calories: {total_calories}-{total_calories + 150} kcal\n"
        f"Approximate protein: {total_protein}-{total_protein + 10} g\n"
        f"Counted ingredients: {', '.join(sorted(set(counted)))}\n"
        f"Note: This is a rough estimate, not a precise nutrition calculation."
    )


# -----------------------------
# LangGraph nodes
# -----------------------------

def parse_request_node(state: ChefState) -> dict[str, Any]:
    prompt = f"""
You are parsing a cooking request.

User request:
{state["user_input"]}

Return ONLY valid JSON with this exact structure:

{{
  "available_ingredients": ["ingredient1", "ingredient2"],
  "preferences": ["quick", "high protein"],
  "task_type": "recipe",
  "question": "short summary"
}}

Allowed task_type values:
- "recipe"
- "shopping"
- "nutrition"

Rules:
- If the user says "high protein", that is a preference, not a nutrition request.
- Choose "nutrition" only if the user asks for calories, macros, nutrition estimate, protein grams, or calorie/protein estimate.
- Choose "shopping" only if the user asks what to buy, missing ingredients, grocery list, or shopping list.
- Otherwise choose "recipe".
"""

    response = llm_json.invoke(prompt)
    parsed = extract_json_value(response.content)

    if not isinstance(parsed, dict):
        parsed = fallback_parse(state["user_input"])

    available = parsed.get("available_ingredients", [])
    preferences = parsed.get("preferences", [])
    task_type = parsed.get("task_type", "recipe")

    if not isinstance(available, list):
        available = split_ingredients(str(available))

    if not isinstance(preferences, list):
        preferences = [str(preferences)]

    available = [clean_ingredient(x) for x in available if clean_ingredient(x)]
    preferences = [str(x).lower().strip() for x in preferences if str(x).strip()]

    if task_type not in {"recipe", "shopping", "nutrition"}:
        task_type = "recipe"

    parsed["available_ingredients"] = available
    parsed["preferences"] = preferences
    parsed["task_type"] = task_type

    search_query = ", ".join(available + preferences)

    if not search_query.strip():
        search_query = state["user_input"]

    return {
        "parsed_request": parsed,
        "search_query": search_query,
        "route": task_type,
        "tool_trace": state["tool_trace"] + ["parse_request_node"],
    }


def retrieve_cookbook_chunks_node(state: ChefState) -> dict[str, Any]:
    raw_result = search_cookbook_tool.invoke(
        {
            "query": state["search_query"],
            "k": 6,
        }
    )

    retrieved_chunks = json.loads(raw_result)

    return {
        "retrieved_chunks": retrieved_chunks,
        "tool_trace": state["tool_trace"] + ["search_cookbook_tool"],
    }


def extract_recipe_candidates_node(state: ChefState) -> dict[str, Any]:
    chunks_for_prompt = []

    for chunk in state["retrieved_chunks"]:
        chunks_for_prompt.append(
            {
                "source": chunk.get("source", "unknown cookbook"),
                "text": chunk.get("chunk_text", "")[:1800],
            }
        )

    prompt = f"""
You are extracting recipe candidates from old public-domain cookbook passages.

User request:
{state["user_input"]}

Parsed request:
{json.dumps(state["parsed_request"], indent=2)}

Retrieved cookbook passages:
{json.dumps(chunks_for_prompt, indent=2)}

Return a JSON object with exactly this structure:

{{
  "candidates": [
    {{
      "recipe_name": "clear modern recipe name",
      "source": "source cookbook filename",
      "ingredients": ["ingredient1", "ingredient2", "ingredient3"],
      "instructions": ["step 1", "step 2", "step 3"],
      "cookbook_evidence": "short sentence explaining which retrieved passage inspired this recipe"
    }}
  ]
}}

Rules:
- Return only JSON.
- Extract 3 to 5 candidates if possible.
- Use the retrieved cookbook passages as the source.
- Prefer recipes related to the user's ingredients.
- It is okay to modernize old cookbook wording.
- Do not invent completely unrelated recipes.
- Ingredients must be lowercase and simple.
- Instructions must be short and practical.
"""

    response = llm_json.invoke(prompt)
    extracted = extract_json_value(response.content)

    candidates = []

    if isinstance(extracted, dict):
        candidates = extracted.get("candidates", [])

    cleaned_candidates = []

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        recipe_name = str(candidate.get("recipe_name", "")).strip()
        source = str(candidate.get("source", "unknown cookbook")).strip()
        ingredients = candidate.get("ingredients", [])
        instructions = candidate.get("instructions", [])
        evidence = str(candidate.get("cookbook_evidence", "")).strip()

        if isinstance(ingredients, str):
            ingredients = split_ingredients(ingredients)

        if isinstance(instructions, str):
            instructions = [instructions]

        ingredients = [
            clean_ingredient(x)
            for x in ingredients
            if clean_ingredient(x)
        ]

        instructions = [
            str(x).strip()
            for x in instructions
            if str(x).strip()
        ]

        if not recipe_name or not ingredients:
            continue

        cleaned_candidates.append(
            {
                "recipe_name": recipe_name,
                "source": source,
                "ingredients": ingredients,
                "instructions": instructions,
                "cookbook_evidence": evidence,
            }
        )

    if not cleaned_candidates:
        cleaned_candidates = [
            {
                "recipe_name": "Fallback simple meal from available ingredients",
                "source": state["retrieved_chunks"][0].get("source", "unknown cookbook")
                if state["retrieved_chunks"]
                else "unknown cookbook",
                "ingredients": state["parsed_request"].get("available_ingredients", []),
                "instructions": [
                    "Cook the main protein until done.",
                    "Cook or warm the rice.",
                    "Combine with onion and yogurt as a sauce or side.",
                ],
                "cookbook_evidence": (
                    "Structured extraction failed, so this fallback uses the user's "
                    "available ingredients."
                ),
            }
        ]

    return {
        "recipe_candidates": cleaned_candidates,
        "tool_trace": state["tool_trace"] + ["extract_recipe_candidates_node"],
    }


def rank_recipe_candidates_node(state: ChefState) -> dict[str, Any]:
    raw_result = rank_recipe_candidates_tool.invoke(
        {
            "available_ingredients_json": json.dumps(
                state["parsed_request"].get("available_ingredients", [])
            ),
            "preferences_json": json.dumps(
                state["parsed_request"].get("preferences", [])
            ),
            "recipe_candidates_json": json.dumps(state["recipe_candidates"]),
        }
    )

    ranked_candidates = json.loads(raw_result)
    selected_recipe = ranked_candidates[0] if ranked_candidates else {}

    return {
        "ranked_candidates": ranked_candidates,
        "selected_recipe": selected_recipe,
        "tool_trace": state["tool_trace"] + ["rank_recipe_candidates_tool"],
    }


def route_after_ranking(state: ChefState) -> str:
    route = state["route"]

    if route not in {"recipe", "shopping", "nutrition"}:
        return "recipe"

    return route


def generate_recipe_node(state: ChefState) -> dict[str, Any]:
    selected = state["selected_recipe"]

    user_ingredients = state["parsed_request"].get("available_ingredients", [])
    used_ingredients = selected.get("used_ingredients", [])
    missing_key = selected.get("missing_key_ingredients", [])
    missing_pantry = selected.get("missing_pantry_or_basic_items", [])
    recipe_name = selected.get("recipe_name", "Selected recipe")

    unused_user_ingredients = [
        ing for ing in user_ingredients
        if ing not in used_ingredients
    ]

    used_text = ", ".join(used_ingredients) if used_ingredients else "none"
    unused_text = ", ".join(unused_user_ingredients) if unused_user_ingredients else "none"
    missing_text = ", ".join(missing_key) if missing_key else "none"
    pantry_text = ", ".join(missing_pantry) if missing_pantry else "basic seasoning such as salt, pepper, or oil if needed"

    prompt = f"""
You are a practical cooking assistant.

Selected recipe name:
{recipe_name}

User request:
{state["user_input"]}

Used ingredients:
{used_text}

Unused user ingredients:
{unused_text}

Missing key ingredients:
{missing_text}

Pantry/basic items:
{pantry_text}

Original selected recipe data:
{json.dumps(selected, indent=2)}

Write the final answer.

Strict rules:
- The best recipe must be exactly: {recipe_name}
- Do not say it uses all user ingredients unless unused user ingredients is "none".
- The recipe uses only these user ingredients: {used_text}.
- These user ingredients are available but optional: {unused_text}.
- The cooking steps must explicitly include every used ingredient.
- If chicken is used, include a step to cook chicken before adding eggs or serving.
- If rice or yogurt is unused, suggest them only as side/addition, not as required.
- Do not mention fallback unless the recipe name contains "fallback".
- Keep it short and practical.

Format:
1. Best recipe
2. Why it fits
3. Ingredients from the user that are used
4. User ingredients not required but optional
5. Extra ingredients needed
6. Simple cooking steps
7. One variation
"""

    response = llm.invoke(prompt)

    return {
        "final_answer": response.content,
        "tool_trace": state["tool_trace"] + ["generate_recipe_node"],
    }


def generate_shopping_node(state: ChefState) -> dict[str, Any]:
    raw_result = shopping_list_tool.invoke(
        {
            "selected_recipe_json": json.dumps(state["selected_recipe"]),
        }
    )

    shopping_data = json.loads(raw_result)

    prompt = f"""
You are a practical grocery planning assistant.

User request:
{state["user_input"]}

Shopping data:
{json.dumps(shopping_data, indent=2)}

Task:
Create a short shopping list.

Answer with:
1. Recipe target
2. Already have
3. Must buy
4. Pantry check
5. Optional upgrades
6. Cheapest version
"""

    response = llm.invoke(prompt)

    return {
        "final_answer": response.content,
        "tool_trace": state["tool_trace"] + ["shopping_list_tool", "generate_shopping_node"],
    }


def generate_nutrition_node(state: ChefState) -> dict[str, Any]:
    raw_result = nutrition_estimator_tool.invoke(
        {
            "selected_recipe_json": json.dumps(state["selected_recipe"]),
        }
    )

    prompt = f"""
You are a practical cooking assistant.

User request:
{state["user_input"]}

Selected recipe:
{json.dumps(state["selected_recipe"], indent=2)}

Nutrition tool result:
{raw_result}

Task:
Give a rough nutrition estimate.

Important:
- Say clearly this is approximate.
- Do not overclaim precision.
- Suggest one simple way to increase protein if relevant.
"""

    response = llm.invoke(prompt)

    return {
        "final_answer": response.content,
        "tool_trace": state["tool_trace"] + ["nutrition_estimator_tool", "generate_nutrition_node"],
    }


# -----------------------------
# Build LangGraph
# -----------------------------

def build_graph():
    graph = StateGraph(ChefState)

    graph.add_node("parse_request", parse_request_node)
    graph.add_node("retrieve_cookbook_chunks", retrieve_cookbook_chunks_node)
    graph.add_node("extract_recipe_candidates", extract_recipe_candidates_node)
    graph.add_node("rank_recipe_candidates", rank_recipe_candidates_node)
    graph.add_node("generate_recipe", generate_recipe_node)
    graph.add_node("generate_shopping", generate_shopping_node)
    graph.add_node("generate_nutrition", generate_nutrition_node)

    graph.add_edge(START, "parse_request")
    graph.add_edge("parse_request", "retrieve_cookbook_chunks")
    graph.add_edge("retrieve_cookbook_chunks", "extract_recipe_candidates")
    graph.add_edge("extract_recipe_candidates", "rank_recipe_candidates")

    graph.add_conditional_edges(
        "rank_recipe_candidates",
        route_after_ranking,
        {
            "recipe": "generate_recipe",
            "shopping": "generate_shopping",
            "nutrition": "generate_nutrition",
        },
    )

    graph.add_edge("generate_recipe", END)
    graph.add_edge("generate_shopping", END)
    graph.add_edge("generate_nutrition", END)

    return graph.compile()


# -----------------------------
# CLI and debug mode
# -----------------------------

def run_with_debug(app, user_input: str):
    state_snapshot = initial_state(user_input)

    print("\n--- DEBUG TRACE ---")

    for event in app.stream(state_snapshot):
        for node_name, updates in event.items():
            state_snapshot.update(updates)

            print(f"\nNode finished: {node_name}")

            if "route" in updates:
                print(f"Route: {updates['route']}")

            if "search_query" in updates:
                print(f"Search query: {updates['search_query']}")

            if "retrieved_chunks" in updates:
                print("Retrieved cookbook sources:")
                for chunk in updates["retrieved_chunks"][:3]:
                    print(f"  - {chunk.get('source')}")

            if "recipe_candidates" in updates:
                print("Extracted candidates:")
                for candidate in updates["recipe_candidates"][:3]:
                    print(f"  - {candidate.get('recipe_name')}")
                    print(f"    Source: {candidate.get('source')}")
                    print(f"    Ingredients: {candidate.get('ingredients')}")

            if "ranked_candidates" in updates:
                print("Top ranked candidates:")
                for candidate in updates["ranked_candidates"][:3]:
                    print(
                        f"  - {candidate.get('recipe_name')} | "
                        f"used={candidate.get('used_ingredients')} | "
                        f"unused/missing={candidate.get('missing_key_ingredients')} | "
                        f"score={candidate.get('final_score')}"
                    )

            if "selected_recipe" in updates:
                recipe = updates["selected_recipe"]
                print(f"Selected recipe: {recipe.get('recipe_name')}")
                print(f"Used ingredients: {recipe.get('used_ingredients')}")
                print(f"Missing key ingredients: {recipe.get('missing_key_ingredients')}")
                print(f"Final score: {recipe.get('final_score')}")

            if "tool_trace" in updates:
                print(f"Tool trace: {updates['tool_trace']}")

    print("\n--- FINAL ANSWER ---")
    print(state_snapshot["final_answer"])
    print("\n" + "-" * 80 + "\n")


def main():
    app = build_graph()
    debug = False

    print("\nCookbook RAG Chef Agent is ready.")
    print("Type 'debug on' to see LangGraph nodes, state, tools, and routing.")
    print("Type 'debug off' to hide debug trace.")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye.")
            break

        if user_input.lower() == "debug on":
            debug = True
            print("Debug mode ON.\n")
            continue

        if user_input.lower() == "debug off":
            debug = False
            print("Debug mode OFF.\n")
            continue

        if debug:
            run_with_debug(app, user_input)
        else:
            result = app.invoke(initial_state(user_input))
            print("\nAgent:")
            print(result["final_answer"])
            print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()