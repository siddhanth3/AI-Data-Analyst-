# 🧠 AI Data Analyst

![GitHub License](https://img.shields.io/github/license/siddhanth3/AI-Data-Analyst-)
![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![OpenAI](https://img.shields.io/badge/LLM-GPT--4o-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)


> **Production-grade, portfolio-defining AI-powered data analyst system.**  
> Ask questions in plain English — get SQL, charts, and deep insights instantly.

---

## 🏗️ System Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  1. Intent Agent │  → Classifies query type (trend/aggregation/top_n/...)
└────────┬────────┘
         │
    ▼
┌─────────────────┐
│  2. Planner Agent│  → Resolves ambiguity, builds execution plan
└────────┬────────┘
         │
    ▼                     ┌──────────────────┐
┌─────────────────┐       │  FAISS Vector DB  │
│  3. SQL Agent   │◄──────│  Few-Shot Examples│
└────────┬────────┘       └──────────────────┘
         │
    ▼
┌─────────────────┐
│ 4. Executor Agent│  → Runs SQL on SQLite, auto-retries on errors
└────────┬────────┘
         │
    ├──────────────────────────┐
    ▼                          ▼
┌──────────────┐    ┌──────────────────┐
│  5. Viz Agent │    │  6. Insight Agent│
│  (Plotly)    │    │  (GPT-4o)        │
└──────────────┘    └──────────────────┘
         │
    ▼
┌───────────────────┐
│ 7. Suggestion Agent│  → 3 follow-up questions
└───────────────────┘
         │
    ▼
┌───────────────────┐
│ Conversation Memory│  → Ring-buffer, 20-turn context
└───────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---|---|
| **NL→SQL** | Schema-aware SQL generation with FAISS few-shot retrieval |
| **Self-Correction** | Auto-retries failing SQL with GPT-4o correction |
| **Data Profiling** | Missing values, distributions, correlations, quality score |
| **Smart Charts** | Auto-selects bar/line/scatter/histogram based on data |
| **Deep Insights** | Quantitative analyst-quality insights with % changes |
| **Follow-ups** | 3 context-aware suggestions after every response |
| **Memory** | 20-turn conversational context for drill-down queries |
| **Anomaly Detection** | Isolation Forest on all numeric columns |
| **PDF Export** | Full session report with profile + query history |
| **CSV Export** | Download any query result instantly |
| **FastAPI Backend** | Full REST API for external integrations |
| **Multi-Dataset** | Load multiple CSVs into same SQLite session |

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/siddhanth3/AI-Data-Analyst-.git
cd AI-Data-Analyst-
pip install -r requirements.txt
```

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=sk-your-key-here
```

### 3. Generate Sample Data

```bash
python generate_sample_data.py
```

### 4. Run the App

```bash
# Streamlit UI (recommended)
streamlit run app.py

# FastAPI backend (separate terminal)
python api.py
```

Open: http://localhost:8501

---

## 💬 Example Queries

```
"What are the top 5 products by revenue?"
"Show monthly sales trend for 2024"
"Which region has the worst performance?"
"Compare online vs in-store channel revenue"
"Find anomalies in daily transaction amounts"
"What is the correlation between price and returns?"
"Drill down into Electronics category by region"
"Which customer segment has the highest average order value?"
```

---

## 📁 Project Structure

```
ai-data-analyst/
├── app.py                  # Streamlit UI (main entry point)
├── api.py                  # FastAPI REST backend
├── analyst_engine.py       # Master orchestrator
├── agents.py               # 7 AI agents (Intent→Suggestion)
├── data_profiler.py        # Automated dataset profiling
├── database.py             # SQLite data layer
├── vector_store.py         # FAISS few-shot retrieval
├── memory.py               # Conversational memory
├── chart_engine.py         # Plotly visualization engine
├── export_engine.py        # PDF report generator
├── config.py               # Centralized configuration
├── generate_sample_data.py # Sample retail dataset
├── requirements.txt        # Dependencies
├── Dockerfile              # Container build
└── data/
    └── sample_retail_sales.csv
```

---

## 🐳 Docker Deployment

```bash
docker build -t ai-data-analyst .
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-... ai-data-analyst
```

---

## ☁️ Streamlit Cloud Deployment

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → set `app.py` as main file
4. Add `OPENAI_API_KEY` in Secrets

---

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/upload` | Upload CSV dataset |
| GET | `/profile` | Dataset profile |
| POST | `/query` | Run NL query |
| GET | `/session` | Export session |
| POST | `/feedback` | Submit feedback |
| GET | `/export/csv` | Download result CSV |
| POST | `/export/pdf` | Download PDF report |

Docs at: http://localhost:8000/docs

---

## 🏆 Tech Stack

- **LLM**: OpenAI GPT-4o
- **Agent Framework**: Custom multi-agent pipeline (LangChain-compatible)
- **Vector DB**: FAISS (cosine similarity)
- **Database**: SQLite via SQLAlchemy
- **UI**: Streamlit + custom CSS
- **API**: FastAPI + Uvicorn
- **Charts**: Plotly Express / Graph Objects
- **Anomaly Detection**: Scikit-learn Isolation Forest
- **PDF Export**: FPDF2

---

## 📊 Performance Targets

- SQL accuracy: ≥ 85% on structured queries
- Self-correction resolves: ~90% of common SQL errors
- Response time: < 8s typical (GPT-4o dependent)
- Context window: 20-turn memory

---

*Built as a portfolio-defining AI engineering project.*

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

**Siddhanth** - [GitHub](https://github.com/siddhanth3)

