# Cookbook RAG Chef Agent

A local AI recipe assistant built with **LangGraph**, **FAISS**, and **Ollama**.

The agent uses public-domain cookbook text as a retrieval database. Given available ingredients and user preferences, it retrieves relevant cookbook passages, extracts recipe candidates, ranks them with tool logic, and generates a practical recipe, shopping list, or rough nutrition estimate.

## What it demonstrates

- LangGraph state management
- LangGraph nodes and edges
- Conditional routing
- Tool-based orchestration
- FAISS vector retrieval
- Local Ollama LLM inference
- Local Ollama embeddings
- RAG over real cookbook text
- Debug tracing of the graph workflow

## Workflow

```text
User request
   ↓
parse_request
   ↓
retrieve_cookbook_chunks
   ↓
extract_recipe_candidates
   ↓
rank_recipe_candidates
   ↓
conditional route:
      recipe → generate_recipe
      shopping → generate_shopping
      nutrition → generate_nutrition
   ↓
Final answer