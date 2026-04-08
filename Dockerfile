FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Smoke check then keep container usable for interactive runs
RUN python -m pytest -q && python main.py demo

CMD ["python", "main.py", "demo"]
