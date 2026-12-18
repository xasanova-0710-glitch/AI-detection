FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml app.py analyze_email.py logreg_sentence_detector.joblib ./
COPY dwmail ./dwmail
COPY image ./image
COPY examples ./examples
COPY headless_browser/*.py ./headless_browser/
RUN python -m pip install --no-cache-dir . && useradd --create-home analyst && mkdir reports && chown analyst reports
USER analyst
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
