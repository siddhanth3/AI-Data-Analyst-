# Dockerfile - AI Data Analyst
FROM python:3.11-slim

WORKDIR /app

# System deps for FAISS, PDF generation
RUN apt-get update && apt-get install -y \
    build-essential libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generate sample data
RUN python generate_sample_data.py

# Expose both Streamlit and FastAPI
EXPOSE 8501 8000

# Default: run Streamlit UI
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
