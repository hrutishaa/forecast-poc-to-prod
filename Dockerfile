FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md config.toml ./
COPY forecast ./forecast
# forecast/datasets/census_retail_sales.csv is package data, so pip install ships it offline.
RUN pip install --no-cache-dir . && python -c "from forecast.data import load_series; load_series('census_retail')" && python -m forecast.train
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "forecast.api:app", "--host", "0.0.0.0", "--port", "8000"]
