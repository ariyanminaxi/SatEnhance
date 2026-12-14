FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

#COPY pyproject.toml
#COPY satenhance/ ./satenhance/
#RUN pip install --no-cache-dir -e .

ENV PYTHONUNBUFFERED=1

VOLUME ["/app/weights", "/data/in", "/data/out"]

ENTRYPOINT ["python", "-c", "import torch; print('CUDA available: ',torch.cuda.is_available()); print('GPU: ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"]
# ENTRYPOINT ["python", "-m", "satenhance.cli"]