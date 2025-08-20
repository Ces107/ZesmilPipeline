import subprocess
import os

def run_step(description, command):
    print(f"🔹 {description}")
    result = subprocess.run(command, shell=True, text=True, capture_output=True)
    if result.returncode != 0:
        print(f"❌ Error en {description}:\n{result.stderr}")
        exit(1)
    print(f"✅ {description} completado")

def main():
    print("\n🚀 Iniciando pipeline MIL\n")
    data_dir = os.environ.get("DATA_DIR", "/app/data")
    steps = [
        ("Test de entorno", "python3 /app/test_environment/main.py"),
        (
            "Entrenamiento modelo MIL",
            f"python3 /app/pipeline/main.py --train_csv {data_dir}/csv/train.csv --val_csv {data_dir}/csv/val.csv --test_csv {data_dir}/csv/test.csv --embedding_dir {data_dir}/embeddings_v2/UNI",
        ),
    ]
    for desc, cmd in steps:
        run_step(desc, cmd)
    print("\n🎯 Pipeline ejecutada con éxito")

if __name__ == "__main__":
    main()
