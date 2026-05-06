# AI Data Analyst - System Architecture

## Multi-Agent Pipeline
Query → IntentAgent → PlannerAgent → SQLAgent → ExecutorAgent → VizAgent → InsightAgent → SuggestionAgent

## Module Map
- core/        : agents, memory, vector store
- data/        : ingestion, profiling, SQLite
- viz/         : chart engine
- insights/    : insight generator
- api/         : FastAPI backend
- ui/          : Streamlit frontend
