import bz2
import os
import shutil

def extract_bz2(bz2_path, output_path):
    print(f"Extraindo {bz2_path}...")
    with bz2.BZ2File(bz2_path, 'rb') as source, open(output_path, 'wb') as target:
        shutil.copyfileobj(source, target)
    print(f"Arquivo extraído para {output_path}")

if __name__ == "__main__":
    # Caminhos dos arquivos
    bz2_path = os.path.join("models", "shape_predictor_68_face_landmarks.dat.bz2")
    output_path = os.path.join("models", "shape_predictor_68_face_landmarks.dat")
    
    # Extrai o arquivo
    extract_bz2(bz2_path, output_path) 