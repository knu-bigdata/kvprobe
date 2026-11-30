FROM nvcr.io/nvidia/pytorch:26.03-py3

ENV TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
WORKDIR /work
COPY requirements.txt requirements-hybrid.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir --no-deps --target /opt/hybrid -r requirements-hybrid.txt
