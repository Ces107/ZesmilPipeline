# Usar una imagen base de PyTorch con CUDA preinstalado
FROM nvcr.io/nvidia/pytorch:23.10-py3

# Establecer el directorio de trabajo
WORKDIR /app

# Instalar dependencias adicionales
RUN pip install pandas scikit-learn openpyxl nystrom_attention

# Copiar los archivos del proyecto
COPY ./main.py /app/
COPY ./pipeline /app/pipeline/
COPY ./test_environment /app/test_environment/

# Dar permisos de ejecución a los scripts principales
RUN chmod +x /app/main.py /app/test_environment/main.py /app/pipeline/main.py

# Comando de inicio
CMD ["python3", "-m", "pipeline.main", "--train_csv", "/app/data/csv/train.csv", "--val_csv", "/app/data/csv/val.csv", "--test_csv", "/app/data/csv/test.csv", "--embedding_dir", "/app/data/embeddings_v2/UNI"]

