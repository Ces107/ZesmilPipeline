import datetime
import os
import sys

# Crear la carpeta de salida si no existe
output_dir = "/app/output"
os.makedirs(output_dir, exist_ok=True)

# Crear un archivo con un mensaje
timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
file_path = f"{output_dir}/output_{timestamp}.txt"

# Abrir el archivo de salida para escritura
with open(file_path, "w") as f:
    # Mensaje inicial
    f.write("Hello, Docker! This file should persist.\n")
    f.write("timestamp: " + timestamp + "\n")
    f.write("=== Output ===\n\n")

# Redirigir stdout y stderr al archivo de salida
class Logger:
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.log = open(file_path, "a")  # Modo "a" para escribir sin borrar contenido previo

    def write(self, message):
        self.terminal.write(message)  # Imprime en pantalla
        self.log.write(message)  # Guarda en el archivo

    def flush(self):  # Necesario para compatibilidad con sys.stdout
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger(file_path)
sys.stderr = sys.stdout  # También redirigir errores al archivo

# Confirmación final
print(f"Archivo creado: {file_path}")
print("--EOF--")


