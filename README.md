# Sistema de Reconhecimento Facial para Controle de Presença

<div align="center">

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/flask-2.0+-green.svg)](https://flask.palletsprojects.com/)
[![DeepFace](https://img.shields.io/badge/deepface-latest-orange.svg)](https://github.com/serengil/deepface)
[![Firebase](https://img.shields.io/badge/firebase-realtime-blue.svg)](https://firebase.google.com/)

</div>

<p align="center">
  <img src="static/images/logo.png" alt="Logo do Sistema" width="200">
</p>

## 📋 Sobre o Projeto

Sistema de controle de presença utilizando reconhecimento facial para laboratórios acadêmicos. O sistema permite o registro automático de presença através de reconhecimento facial, oferecendo uma solução moderna e eficiente para controle de frequência.

### 🎯 Funcionalidades Principais

- **Reconhecimento Facial em Tempo Real**
  - Detecção e reconhecimento facial instantâneo
  - Suporte a múltiplos rostos simultâneos
  - Interface intuitiva para registro de presença

- **Gestão de Usuários**
  - Cadastro de alunos e professores
  - Gerenciamento de perfis
  - Histórico de presenças

- **Controle de Laboratórios**
  - Registro de presença por laboratório
  - Histórico detalhado de frequência
  - Exportação de relatórios em CSV

- **Interface Administrativa**
  - Painel de controle para gestão
  - Visualização de estatísticas
  - Gerenciamento de usuários

## 🚀 Tecnologias Utilizadas

- **Backend**
  - Python 3.8+
  - Flask (Framework Web)
  - DeepFace (Reconhecimento Facial)
  - Firebase (Banco de Dados em Tempo Real)

- **Frontend**
  - HTML5
  - CSS3
  - JavaScript
  - Font Awesome (Ícones)

## 💻 Pré-requisitos

- Python 3.8 ou superior
- Webcam
- Conexão com internet
- Conta no Firebase

## 🔧 Instalação

1. Clone o repositório:
```bash
git clone https://github.com/seu-usuario/lia-attendance-system.git
cd lia-attendance-system
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

3. Configure o Firebase:
   - Crie um projeto no Firebase
   - Baixe o arquivo de configuração
   - Coloque o arquivo na pasta `configs`

4. Execute o sistema:
```bash
python app.py
```

## 📁 Estrutura do Projeto

```
lia-attendance-system/
├── app.py                 # Aplicação principal
├── configs/              # Configurações do sistema
├── detection/            # Módulos de detecção facial
├── static/              # Arquivos estáticos
│   ├── images/         # Imagens do sistema
│   └── recognized/     # Imagens reconhecidas
├── template/           # Templates HTML
└── utils/             # Utilitários
```

## 🔐 Segurança

- Autenticação de professores
- Proteção contra falsificação de presença
- Validação de dados
- Logs de atividades

## 📊 Funcionalidades Detalhadas

### Registro de Presença
- Reconhecimento facial em tempo real
- Registro automático de presença
- Validação de identidade

### Gestão de Usuários
- Cadastro de novos usuários
- Edição de perfis
- Exclusão de usuários
- Histórico de atividades

### Relatórios
- Exportação de dados em CSV
- Filtros por data e tipo de usuário
- Visualização de estatísticas

## 🤝 Contribuição

Contribuições são bem-vindas! Para contribuir:

1. Faça um fork do projeto
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## 📝 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

## 👥 Autores

- **Seu Nome** - *Desenvolvimento Inicial* - [seu-usuario](https://github.com/seu-usuario)

## 🙏 Agradecimentos

- [DeepFace](https://github.com/serengil/deepface) - Framework de reconhecimento facial
- [Firebase](https://firebase.google.com/) - Banco de dados em tempo real
- [Flask](https://flask.palletsprojects.com/) - Framework web
