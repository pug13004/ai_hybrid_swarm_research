# Hybrid Augmentation Framework Dockerfile
# Optimized for free-tier GPU resources with 8GB VRAM constraint

FROM nvidia/cuda:12.1-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_VISIBLE_DEVICES=0
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    python3-venv \
    git \
    wget \
    curl \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create Python virtual environment
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
RUN pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies
RUN pip install numpy==1.24.3 \
    pandas==2.0.3 \
    scikit-learn==1.3.0 \
    matplotlib==3.7.2 \
    seaborn==0.12.2 \
    tqdm==4.65.0 \
    Pillow==10.0.0 \
    opencv-python==4.7.1.72 \
    scipy==1.10.1 \
    imageio==2.28.1

# Install ML/DL dependencies
RUN pip install timm==0.9.2 \
    torchmetrics==0.11.1 \
    pytorch-metric-learning==2.3.0 \
    pytorch-lightning==2.0.1 \
    accelerate==0.20.3

# Install hyperparameter optimization
RUN pip install optuna==3.2.0 \
    ConfigSpace==0.6.0

# Install MLflow (optional)
RUN pip install mlflow==2.5.0

# Install optional dependencies
RUN pip install diffusers==0.18.0 \
    transformers==4.30.0 \
    featuretools==1.22.0 \
    category_encoders==2.6.0 \
    tsfresh==0.20.0

# Install development tools
RUN pip install black==23.0.0 \
    flake8==6.0.0 \
    mypy==1.4.0 \
    pytest==7.4.0

# Install configuration management
RUN pip install hydra-core==1.3.0 \
    omegaconf==2.3.0 \
    rich==13.0.0

# Create working directory
WORKDIR /workspace

# Copy requirements and framework
COPY requirements.txt .
COPY pyproject.toml .
COPY hybrid_augmentation_framework/ ./hybrid_augmentation_framework/
COPY demo.py .
COPY README.md .

# Install the framework in development mode
RUN pip install -e .[all]

# Set permissions
RUN chmod +x demo.py

# Create directories for experiments and data
RUN mkdir -p /workspace/experiments \
    /workspace/data \
    /workspace/logs \
    /workspace/checkpoints \
    /workspace/results

# Set default command
CMD ["python", "demo.py", "--model", "efficientnet_v2_s", "--log-level", "INFO"]

# Add labels
LABEL maintainer="ChampionAgent Research Team"
LABEL description="Hybrid Augmentation Framework - Ultra-Enhanced Deep Learning Research"
LABEL version="1.0.0"
LABEL cuda.version="12.1"
LABEL python.version="3.10"

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, Device count: {torch.cuda.device_count()}')" || exit 1