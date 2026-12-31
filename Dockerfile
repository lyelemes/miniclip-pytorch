FROM python:3.11-slim

WORKDIR /app

# CPU build of PyTorch keeps the image much smaller than the GPU build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY deployment/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY miniclip/ miniclip/
COPY deployment/ deployment/

ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]
