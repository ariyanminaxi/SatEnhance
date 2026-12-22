FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY satenhance/ ./satenhance/
RUN pip install --no-cache-dir -e ".[sr]"
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0
RUN sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' /opt/conda/lib/python3.10/site-packages/basicsr/data/degradations.py

ENV PYTHONUNBUFFERED=1

VOLUME ["/data/in", "/data/out"]

# ENTRYPOINT ["python", "-c", "import torch; print('CUDA available: ',torch.cuda.is_available()); print('GPU: ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"]
CMD ["bash"]