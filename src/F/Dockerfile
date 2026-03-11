FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

# L'argument baseUrlPath est crucial pour que Streamlit fonctionne derrière le /app de Nginx
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.baseUrlPath=/app", "--server.address=0.0.0.0"]