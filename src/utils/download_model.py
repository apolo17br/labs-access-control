import requests
import os

def download_file(url, save_path):
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    with open(save_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

if __name__ == "__main__":
    url = "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2"
    save_path = os.path.join("models", "shape_predictor_68_face_landmarks.dat.bz2")
    
    print("Baixando o modelo...")
    download_file(url, save_path)
    print(f"Modelo salvo em {save_path}") 