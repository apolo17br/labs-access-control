import os
import random
import shutil
from itertools import islice
from ultralytics import YOLO

def create_data_yaml(output_folder="Dataset/SplitData"):
    """
    Cria o arquivo data.yaml para treinamento
    """
    classes = ["fake", "real"]
    
    data_yaml = f"""path: {output_folder}
train: train/images
val: val/images
test: test/images

nc: {len(classes)}
names: {classes}"""
    
    with open(f"{output_folder}/data.yaml", 'w') as f:
        f.write(data_yaml)
    
    print("Arquivo data.yaml criado!")

def split_data(input_folder="Dataset/DataCollect", output_folder="Dataset/SplitData"):
    """
    Divide os dados em treino, validação e teste
    """
    split_ratio = {"train": 0.7, "val": 0.2, "test": 0.1}
    classes = ["fake", "real"]
    
    # Remover pasta de saída se existir
    try:
        shutil.rmtree(output_folder)
    except OSError:
        pass
    
    # Criar diretórios
    os.makedirs(f"{output_folder}/train/images", exist_ok=True)
    os.makedirs(f"{output_folder}/train/labels", exist_ok=True)
    os.makedirs(f"{output_folder}/val/images", exist_ok=True)
    os.makedirs(f"{output_folder}/val/labels", exist_ok=True)
    os.makedirs(f"{output_folder}/test/images", exist_ok=True)
    os.makedirs(f"{output_folder}/test/labels", exist_ok=True)
    
    # Obter nomes dos arquivos
    if not os.path.exists(input_folder):
        print(f"Pasta {input_folder} não encontrada!")
        return
    
    list_names = os.listdir(input_folder)
    unique_names = []
    
    for name in list_names:
        if name.endswith('.jpg'):
            unique_names.append(name.split('.')[0])
    
    unique_names = list(set(unique_names))
    
    if not unique_names:
        print("Nenhum arquivo de imagem encontrado!")
        return
    
    # Embaralhar
    random.shuffle(unique_names)
    
    # Calcular tamanhos
    len_data = len(unique_names)
    len_train = int(len_data * split_ratio['train'])
    len_val = int(len_data * split_ratio['val'])
    len_test = int(len_data * split_ratio['test'])
    
    # Adicionar imagens restantes ao treino
    if len_data != len_train + len_test + len_val:
        remaining = len_data - (len_train + len_test + len_val)
        len_train += remaining
    
    # Dividir a lista
    length_to_split = [len_train, len_val, len_test]
    input_iter = iter(unique_names)
    output = [list(islice(input_iter, elem)) for elem in length_to_split]
    
    print(f'Total de imagens: {len_data}')
    print(f'Divisão: Treino={len(output[0])}, Val={len(output[1])}, Test={len(output[2])}')
    
    # Copiar arquivos
    sequence = ['train', 'val', 'test']
    for i, out in enumerate(output):
        for file_name in out:
            # Copiar imagem
            src_img = f'{input_folder}/{file_name}.jpg'
            dst_img = f'{output_folder}/{sequence[i]}/images/{file_name}.jpg'
            if os.path.exists(src_img):
                shutil.copy(src_img, dst_img)
            
            # Copiar label
            src_txt = f'{input_folder}/{file_name}.txt'
            dst_txt = f'{output_folder}/{sequence[i]}/labels/{file_name}.txt'
            if os.path.exists(src_txt):
                shutil.copy(src_txt, dst_txt)
    
    print("Divisão de dados concluída!")
    create_data_yaml(output_folder)

def train_model(data_yaml_path="Dataset/SplitData/data.yaml", epochs=50):
    """
    Treina o modelo YOLO
    """
    if not os.path.exists(data_yaml_path):
        print(f"Arquivo {data_yaml_path} não encontrado!")
        return
    
    # Usar modelo base YOLOv8n
    model = YOLO('yolov8n.pt')
    
    print("Iniciando treinamento...")
    print(f"Arquivo de dados: {data_yaml_path}")
    print(f"Épocas: {epochs}")
    
    # Treinar o modelo
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=640,
        batch=16,
        name='liveness_model'
    )
    
    print("Treinamento concluído!")
    print(f"Modelo salvo em: {model.export()}")

def main():
    print("=== Sistema de Treinamento de Liveness Detection ===")
    print("1. Dividir dados")
    print("2. Treinar modelo")
    print("3. Dividir dados e treinar")
    print("4. Sair")
    
    while True:
        choice = input("\nEscolha uma opção (1-4): ")
        
        if choice == '1':
            split_data()
        elif choice == '2':
            train_model()
        elif choice == '3':
            split_data()
            train_model()
        elif choice == '4':
            break
        else:
            print("Opção inválida!")

if __name__ == "__main__":
    main()
