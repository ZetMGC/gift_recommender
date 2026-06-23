FROM python:3.10-slim

WORKDIR /app

# системные зависимости (важно для numpy + sklearn + torch)
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

# зависимости Python
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# копируем проект
COPY . .

# порт FastAPI
EXPOSE 8000

# запуск сервера
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
