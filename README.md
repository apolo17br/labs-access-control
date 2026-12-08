# Labs Access Control

Aplicação Flask de controle de presença por reconhecimento facial. O computador que executa o servidor captura a imagem, compara a face com os cadastros e registra a presença no Firebase. Para experimentar com webcam USB ou integrada, execute o servidor no computador ao qual a câmera está conectada.

## Executar localmente

### 1. Preparar o ambiente

O ambiente registrado no projeto usava Windows e Python 3.12.0. O arquivo de dependências estabelece versões mínimas. A resolução atual dos pacotes ainda precisa ser validada em uma instalação limpa.

No PowerShell, com Git e Python 3.12 instalados e acesso ao repositório privado:

```powershell
git clone https://github.com/apolo17br/labs-access-control.git
cd labs-access-control
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt deepface dlib firebase-admin python-dotenv PyYAML
```

No Linux ou macOS, substitua os comandos de criação e ativação por `python3.12 -m venv .venv` e `source .venv/bin/activate`. Se o pip precisar compilar dlib, o computador também precisa de CMake e de um compilador C++ compatível.

| Dependência | Uso |
|---|---|
| Flask, Werkzeug | Interface web, rotas, uploads e autenticação do professor |
| OpenCV e dlib | Captura, processamento da imagem e localização de pontos faciais |
| DeepFace, TensorFlow e Keras | Extração das características faciais com FaceNet |
| NumPy e SciPy | Operações numéricas e comparação das representações faciais |
| Firebase Admin SDK | Acesso ao Realtime Database e ao Storage |
| python-dotenv e PyYAML | Leitura das configurações locais |

### 2. Configurar o Firebase e o login do professor

Obtenha com o responsável pelo projeto acesso a um Firebase de desenvolvimento com Realtime Database, Storage e uma conta de serviço autorizada. Guarde o JSON da conta de serviço fora da pasta do repositório.

Crie um arquivo `.env` na raiz. Substitua os valores de exemplo:

```dotenv
FIREBASE_ADMIN_SDK_PATH=C:/credenciais/labs-dev.json
FIREBASE_STORAGE_BUCKET=nome-exato-do-bucket
JWT_SECRET_KEY=segredo-local-gerado
```

Edite os campos correspondentes no arquivo local `configs/database.yaml`, preservando as demais configurações. O Flask inicializa o Firebase com os valores da seção `firebase` do YAML, embora o carregamento de configurações também exija as três variáveis acima. Use o mesmo caminho e bucket nos dois locais. Copie a URL e o nome do bucket do seu projeto Firebase.

```yaml
firebase:
  pathToServiceAccount: "C:/credenciais/labs-dev.json"
  databaseURL: "https://URL-DO-SEU-REALTIME-DATABASE"
  storageBucket: "nome-exato-do-bucket"
teacher:
  password_hash: "hash-da-senha-do-professor"
flask:
  secret_key: "segredo-local-da-sessao"
```

Para gerar um segredo, execute `python -c "import secrets; print(secrets.token_hex(32))"`. Gere valores próprios para JWT e sessão. Para gerar o hash da senha do professor sem exibir a senha no terminal:

```console
python -c "from getpass import getpass; from werkzeug.security import generate_password_hash; print(generate_password_hash(getpass()))"
```

Mantenha as credenciais, os segredos e as alterações locais com esses valores fora dos commits.

### 3. Conferir o modelo de alinhamento

O programa carrega `models/shape_predictor_68_face_landmarks.dat` na inicialização. Se existir somente o arquivo compactado, execute `python extract_model.py`. Se ambos estiverem ausentes, execute na raiz:

```console
python download_model.py
python extract_model.py
```

### 4. Iniciar e fazer o primeiro reconhecimento

```console
python app.py
```

Abra **http://127.0.0.1:5000/** no próprio computador. Esse comando inicia o servidor Flask de desenvolvimento. A aplicação FastAPI em `src/main.py` é uma entrada separada. Para acompanhar a inicialização, observe no terminal se o Firebase foi inicializado e se o dispositivo de vídeo abriu.

1. Abra a tela de cadastro (`/add_info`). Use a webcam local, capture a foto ou envie uma imagem e conclua os campos solicitados.
2. Abra o reconhecimento em tempo real (`/real_time`) e apresente a mesma pessoa à webcam. Observe se o cadastro é identificado.
3. No fluxo de presença, use o login de professor quando solicitado, selecione a turma e confira o registro na tela de presença ou no histórico. A identificação de uma face e a gravação de uma presença são etapas distintas.

## Organização funcional

```mermaid
flowchart TD
    A["Interface web"] --> B["Cadastro e atualização"]
    A --> C["Captura por webcam ou câmera IP"]
    A --> D["Gestão de presença"]
    B --> E["Gravar cadastro e foto"]
    E --> F["Atualizar base de características faciais"]
    C --> G["Detectar e alinhar a face"]
    G --> H["Extrair características com FaceNet"]
    H --> I["Comparar com os cadastros"]
    F --> I
    I --> J["Informar resultado do reconhecimento"]
    J --> K["Registrar presença quando aplicável"]
    D --> K
    D --> L["Consultar turma e histórico"]
```

| Função do sistema | Principais pontos da implementação |
|---|---|
| Cadastrar e manter alunos | `submit_info`, `edit_student`, `remove_student` e `recapture` |
| Capturar vídeo e alternar a fonte | `CameraManager`, `switch_camera`, `gen_frames` e `gen_frames_real_time` |
| Preparar a imagem e extrair características | `preprocess_frame`, `detect_faces`, `align_face` e `extract_features` |
| Comparar com a base | `reload_database_cache`, `match_with_database` e `match_face` |
| Registrar e consultar presença | `select_class`, `register_attendance` e `get_attendance_history` |
| Consultar imagens armazenadas | `get_signed_url`, `list_cloud_files` e `storage_diagnostics` |

## Problemas frequentes na primeira execução

| Sintoma | O que conferir |
|---|---|
| Erro de variável obrigatória ao iniciar | Verifique os nomes e valores das três entradas do `.env` na raiz. |
| Falha ao abrir o arquivo de pontos faciais | Confira se o arquivo `.dat` está descompactado dentro de `models/`. |
| Página abre, mas cadastro ou consulta falham | Confira a mensagem de inicialização do Firebase, o caminho do JSON, a URL do banco, o bucket e as permissões da conta de desenvolvimento. |
| Webcam sem imagem | O OpenCV tenta o dispositivo local de índice 0. Confira se o sistema permite acesso à câmera pelo Python e se outro aplicativo está usando o dispositivo. |
| Erro ao importar um pacote | Confira se o ambiente virtual está ativo e se a instalação dos pacotes adicionais da etapa 1 terminou sem erros. |

O reconhecimento utiliza a biblioteca [DeepFace](https://github.com/serengil/deepface). A licença do repositório está em [LICENSE](LICENSE).
