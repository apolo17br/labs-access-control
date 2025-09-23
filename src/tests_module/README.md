# Módulo de Instrumentação e Testes - Sistema de Reconhecimento Facial

Este módulo fornece funcionalidades completas para instrumentação, testes e análise de métricas do sistema de reconhecimento facial.

## 📋 Funcionalidades

### 🎯 Captura e Processamento
- **Captura ao vivo**: Captura frames da câmera selecionada para testes
- **Upload de arquivos**: Upload de imagens locais para processamento
- **Processamento completo**: Detecção, alinhamento, extração de embedding, comparação e liveness
- **Tolerância configurável**: Sistema de tolerância para tentativas de reconhecimento

### 📊 Análise de Métricas
- **Métricas de reconhecimento**: Acurácia, precisão, recall, F1, FMR, FNMR
- **Métricas de liveness**: APCER, BPCER, ACER
- **Análise de latência**: Latências por etapa do pipeline
- **Análise por cenário**: Performance por pose, fundo, distância, etc.
- **Curvas ROC/DET**: Análise de threshold para geração de curvas

### 🔍 Auditoria e Validação
- **Interface de auditoria**: Revisão e validação manual de tentativas
- **Marcação de correção**: Sistema para marcar se o algoritmo acertou ou errou
- **Observações**: Campo para adicionar observações sobre tentativas
- **Filtros avançados**: Filtros por sessão, data, status de validação

### 📈 Exportação e Relatórios
- **Exportação CSV**: Exportação completa de dados para análise externa
- **Consultas SQL**: Consultas prontas para análise de métricas
- **Relatórios visuais**: Interface web para visualização de resultados

## 🚀 Instalação e Configuração

### 1. Estrutura de Arquivos
```
src/tests_module/
├── __init__.py              # Configurações do módulo
├── database.py              # Acesso ao banco de dados
├── image_processor.py       # Processamento de imagens
├── endpoints.py             # Rotas Flask
├── analysis.py              # Motor de análise
├── database_schema.sql      # Esquema do banco de dados
├── analysis_queries.sql     # Consultas SQL para análise
└── README.md               # Este arquivo

src/template/tests/
├── dashboard.html           # Dashboard principal
├── new_session.html         # Criação de sessão
├── session_detail.html      # Detalhes da sessão
└── audit.html              # Interface de auditoria
```

### 2. Configuração do Banco de Dados

Execute o arquivo `database_schema.sql` para criar as tabelas necessárias:

```sql
-- Execute o arquivo completo
source src/tests_module/database_schema.sql;
```

### 3. Integração com o Sistema Principal

Adicione ao seu `app.py`:

```python
# Importar o módulo de testes
from src.tests_module.endpoints import register_test_endpoints

# Registrar endpoints (após inicializar camera_manager e database_cache)
test_endpoints = register_test_endpoints(app, camera_manager, database_cache)
```

### 4. Configuração de Diretórios

O módulo criará automaticamente a estrutura de diretórios:
```
data/recognition_tests/
├── 2024-01-15/
│   ├── uuid1.jpg
│   └── uuid2.jpg
├── 2024-01-16/
│   └── uuid3.jpg
└── ...
```

## 📖 Como Usar

### 1. Criar uma Sessão de Teste

1. Acesse `/tests/sessions/new`
2. Preencha as informações básicas (título, operador, descrição)
3. Configure parâmetros da câmera (modelo, rede, resolução, etc.)
4. Defina condições do ambiente (distância, iluminação, pose, etc.)
5. Configure parâmetros de reconhecimento (threshold, zoom, tolerância)
6. Clique em "Criar Sessão"

### 2. Executar Testes

#### Captura ao Vivo
```javascript
// Exemplo de captura via API
fetch('/tests/capture/session_id', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
        claimed_identity: 'João Silva',
        true_identity: 'João Silva',
        is_genuine: true,
        threshold: 0.6,
        zoom: 1.0,
        tolerance_seconds: 0,
        check_spoofing: false
    })
});
```

#### Upload de Arquivo
```javascript
// Exemplo de upload via API
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('claimed_identity', 'João Silva');
formData.append('true_identity', 'João Silva');
formData.append('is_genuine', 'true');

fetch('/tests/upload/session_id', {
    method: 'POST',
    body: formData
});
```

### 3. Auditoria de Resultados

1. Acesse `/tests/audit`
2. Use os filtros para encontrar tentativas específicas
3. Clique no botão de edição para validar uma tentativa
4. Marque se o algoritmo acertou ou errou
5. Adicione observações se necessário
6. Salve a validação

### 4. Análise de Métricas

1. Acesse `/tests/analysis/session_id` para análise de uma sessão específica
2. Use as consultas SQL em `analysis_queries.sql` para análises customizadas
3. Exporte dados em CSV para análise externa

## 🔧 Configurações

### Parâmetros do Módulo

Acesse `/tests/config` para configurar:

- **module_enabled**: Ativar/desativar o módulo
- **base_directory**: Diretório base para armazenamento
- **max_tolerance_seconds**: Tempo máximo de tolerância
- **default_threshold**: Threshold padrão
- **default_zoom**: Zoom padrão
- **max_file_size_mb**: Tamanho máximo de arquivo
- **allowed_extensions**: Extensões permitidas

### Configuração via Código

```python
# Em src/tests_module/__init__.py
ENABLED = True  # Ativar/desativar módulo
BASE_DIR = "data/recognition_tests"
MAX_TOLERANCE_SECONDS = 30
DEFAULT_THRESHOLD = 0.6
DEFAULT_ZOOM = 1.0
```

## 📊 Análise de Dados

### Métricas Calculadas

#### Reconhecimento
- **TP (True Positives)**: Genuínos aceitos corretamente
- **FP (False Positives)**: Impostores aceitos incorretamente
- **TN (True Negatives)**: Impostores rejeitados corretamente
- **FN (False Negatives)**: Genuínos rejeitados incorretamente

#### Métricas Derivadas
- **Acurácia**: (TP + TN) / (TP + FP + TN + FN)
- **Precisão**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: 2 × (Precisão × Recall) / (Precisão + Recall)
- **FMR**: FP / (FP + TN) - False Match Rate
- **FNMR**: FN / (FN + TP) - False Non-Match Rate

#### Liveness
- **APCER**: Attack Presentation Classification Error Rate
- **BPCER**: Bona Fide Presentation Classification Error Rate
- **ACER**: Average Classification Error Rate

### Como Derivar TP/FP/TN/FN

```sql
-- Exemplo de cálculo
SELECT 
    SUM(CASE WHEN is_genuine = 1 AND decision_accept = 1 AND human_correct = 1 THEN 1 ELSE 0 END) as TP,
    SUM(CASE WHEN is_genuine = 0 AND decision_accept = 1 AND human_correct = 0 THEN 1 ELSE 0 END) as FP,
    SUM(CASE WHEN is_genuine = 0 AND decision_accept = 0 AND human_correct = 1 THEN 1 ELSE 0 END) as TN,
    SUM(CASE WHEN is_genuine = 1 AND decision_accept = 0 AND human_correct = 0 THEN 1 ELSE 0 END) as FN
FROM test_attempts 
WHERE human_validated = 1;
```

### Análise de Threshold

Para gerar curvas ROC/DET e calcular EER:

1. Use a consulta de análise de threshold em `analysis_queries.sql`
2. Varie o threshold de 0.1 a 0.9 com incrementos de 0.05
3. Para cada threshold, calcule FPR e TPR
4. Plote FPR vs TPR para curva ROC
5. Plote FMR vs FNMR para curva DET
6. EER é o ponto onde FMR = FNMR

### Cálculo de Latências

As latências são calculadas automaticamente pelos timestamps:

```python
# Exemplo de cálculo de latência
capture_latency = (frame_ready_timestamp - capture_timestamp).total_seconds() * 1000
preprocessing_latency = (preprocessing_done_timestamp - frame_ready_timestamp).total_seconds() * 1000
inference_latency = (inference_done_timestamp - preprocessing_done_timestamp).total_seconds() * 1000
search_latency = (comparison_done_timestamp - inference_done_timestamp).total_seconds() * 1000
ui_latency = (final_decision_timestamp - comparison_done_timestamp).total_seconds() * 1000
total_latency = capture_latency + preprocessing_latency + inference_latency + search_latency + ui_latency
```

## 🔒 Segurança e Validação

### Validação de Entrada
- Verificação de tipos de arquivo permitidos
- Validação de tamanho de arquivo
- Sanitização de dados de entrada
- Validação de parâmetros numéricos

### Transações Atômicas
- Gravação de imagem e registro no banco são atômicas
- Rollback automático em caso de erro
- Limpeza de arquivos temporários em caso de falha

### Controle de Acesso
- Módulo pode ser ativado/desativado facilmente
- Configurações protegidas por autenticação
- Logs de auditoria para todas as operações

## 🐛 Troubleshooting

### Problemas Comuns

1. **Módulo não aparece**: Verifique se `ENABLED = True` em `__init__.py`
2. **Erro de banco**: Execute o schema SQL e verifique conexão
3. **Imagens não salvam**: Verifique permissões do diretório `data/recognition_tests`
4. **Latências incorretas**: Verifique se os timestamps estão sendo registrados

### Logs e Debug

```python
import logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger('tests_module')
```

### Limpeza de Dados

```sql
-- Limpar tentativas antigas (cuidado!)
DELETE FROM test_attempts WHERE created_at < DATE_SUB(NOW(), INTERVAL 90 DAY);
DELETE FROM test_images WHERE created_at < DATE_SUB(NOW(), INTERVAL 90 DAY);
```

## 📚 Referências

- [ISO/IEC 19795-1:2006](https://www.iso.org/standard/41447.html) - Biometric performance testing
- [NIST FRVT](https://www.nist.gov/programs-projects/face-recognition-vendor-test-frvt) - Face Recognition Vendor Test
- [ROC Curves](https://en.wikipedia.org/wiki/Receiver_operating_characteristic) - Receiver Operating Characteristic
- [DET Curves](https://en.wikipedia.org/wiki/Detection_error_tradeoff) - Detection Error Tradeoff

## 🤝 Contribuição

Para contribuir com o módulo:

1. Mantenha a compatibilidade com o sistema principal
2. Adicione testes para novas funcionalidades
3. Documente mudanças na API
4. Siga o padrão de código existente
5. Atualize este README quando necessário

## 📄 Licença

Este módulo segue a mesma licença do sistema principal de reconhecimento facial.
