"""
Exemplo de integração do módulo de testes com o sistema principal
"""

# Exemplo de como integrar o módulo de testes ao seu app.py existente

def integrate_with_existing_app():
    """
    Exemplo de integração com o sistema principal
    """
    
    # 1. Importe o módulo de integração
    from src.tests_module.integration import integrate_test_module
    
    # 2. No seu app.py, após inicializar camera_manager e database_cache:
    
    # Exemplo de integração (adicione ao final do seu app.py):
    """
    # ... seu código existente ...
    
    # Inicializa o gerenciador de câmeras
    camera_manager = CameraManager()
    
    # Carrega o cache de embeddings
    database_cache = reload_database_cache()
    
    # Integra o módulo de testes
    test_module = integrate_test_module(app, camera_manager, database_cache)
    
    if test_module and test_module.is_enabled():
        print("✅ Módulo de testes integrado com sucesso!")
        print(f"📊 Dashboard disponível em: /tests")
        print(f"🔧 Configurações disponíveis em: /tests/config")
    else:
        print("⚠️ Módulo de testes não foi integrado (desabilitado ou erro)")
    
    # ... resto do seu código ...
    """
    
    # 3. Para ativar/desativar o módulo dinamicamente:
    
    """
    # Ativar módulo
    if test_module:
        test_module.enable()
    
    # Desativar módulo
    if test_module:
        test_module.disable()
    
    # Verificar status
    if test_module:
        status = test_module.get_status()
        print(f"Módulo habilitado: {status['enabled']}")
    """
    
    # 4. Para usar as APIs de teste:
    
    """
    # Exemplo de captura via API
    import requests
    
    # Capturar frame da câmera
    response = requests.post('http://localhost:5000/tests/capture/session_id', 
                           json={
                               'claimed_identity': 'João Silva',
                               'true_identity': 'João Silva',
                               'is_genuine': True,
                               'threshold': 0.6,
                               'zoom': 1.0,
                               'tolerance_seconds': 0,
                               'check_spoofing': False
                           })
    
    if response.status_code == 200:
        result = response.json()
        print(f"Tentativa processada: {result['attempt_id']}")
        print(f"Decisão: {result['recognition_result']['decision_accept']}")
    """
    
    # 5. Para configurar o módulo via variáveis de ambiente:
    
    """
    # Defina estas variáveis de ambiente antes de executar o app:
    export TESTS_MODULE_ENABLED=true
    export TESTS_BASE_DIRECTORY="data/recognition_tests"
    export TESTS_DEFAULT_THRESHOLD=0.6
    export TESTS_DEFAULT_ZOOM=1.0
    export TESTS_MAX_TOLERANCE=30
    export TESTS_MAX_FILE_SIZE=10
    export TESTS_ALLOWED_EXTENSIONS="jpg,jpeg,png,gif"
    export TESTS_AUTO_CLEANUP=90
    export TESTS_DB_HOST="localhost"
    export TESTS_DB_DATABASE="facial_recognition"
    export TESTS_DB_USER="root"
    export TESTS_DB_PASSWORD=""
    """

def example_usage():
    """
    Exemplo de uso das funcionalidades do módulo
    """
    
    # 1. Criar uma sessão de teste
    """
    POST /tests/sessions/new
    {
        "title": "Teste de Reconhecimento - Laboratório A",
        "description": "Testes de reconhecimento facial no laboratório A",
        "operator_name": "João Silva",
        "camera_model": "Logitech C920",
        "network_type": "USB",
        "resolution_width": 1920,
        "resolution_height": 1080,
        "fps": 30,
        "distance_meters": 1.5,
        "camera_height_cm": 120,
        "illuminance_lux": 500,
        "pose_type": "frontal",
        "background_type": "uniforme",
        "occlusion_type": "nenhuma",
        "headwear_type": "nenhum",
        "plurality": "individual",
        "default_threshold": 0.6,
        "default_zoom": 1.0,
        "default_tolerance_seconds": 0,
        "notes": "Testes com iluminação controlada"
    }
    """
    
    # 2. Capturar frame para teste
    """
    POST /tests/capture/{session_id}
    {
        "claimed_identity": "Maria Santos",
        "true_identity": "Maria Santos",
        "is_genuine": true,
        "threshold": 0.6,
        "zoom": 1.0,
        "tolerance_seconds": 0,
        "check_spoofing": false,
        "camera_model": "Logitech C920",
        "network_type": "USB",
        "distance_meters": 1.5,
        "pose_type": "frontal",
        "background_type": "uniforme"
    }
    """
    
    # 3. Upload de arquivo para teste
    """
    POST /tests/upload/{session_id}
    Content-Type: multipart/form-data
    
    file: [arquivo de imagem]
    claimed_identity: "Pedro Oliveira"
    true_identity: "Pedro Oliveira"
    is_genuine: true
    threshold: 0.6
    zoom: 1.0
    tolerance_seconds: 0
    check_spoofing: false
    """
    
    # 4. Validar tentativa manualmente
    """
    POST /tests/audit/{attempt_id}/validate
    {
        "human_correct": true,
        "observations": "Reconhecimento correto, boa qualidade da imagem"
    }
    """
    
    # 5. Obter análise de uma sessão
    """
    GET /tests/analysis/{session_id}
    """
    
    # 6. Exportar dados de uma sessão
    """
    GET /tests/export/{session_id}?format=csv
    """

def example_analysis_queries():
    """
    Exemplo de como usar as consultas SQL de análise
    """
    
    # 1. Executar consultas de métricas básicas
    """
    -- Contagem de TP/FP/TN/FN por sessão
    SELECT 
        ts.title as session_title,
        COUNT(*) as total_attempts,
        SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) as true_positives,
        SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END) as false_positives,
        SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 0 AND ta.human_correct = 1 THEN 1 ELSE 0 END) as true_negatives,
        SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 0 AND ta.human_correct = 0 THEN 1 ELSE 0 END) as false_negatives
    FROM test_sessions ts
    LEFT JOIN test_attempts ta ON ts.id = ta.session_id
    WHERE ta.human_validated = 1 AND ta.soft_deleted = 0
    GROUP BY ts.id, ts.title
    ORDER BY ts.started_at DESC;
    """
    
    # 2. Calcular métricas de performance
    """
    -- Precisão, Recall, F1 e Acurácia por sessão
    SELECT 
        ts.title as session_title,
        COUNT(*) as total_validated_attempts,
        (SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
         SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 0 AND ta.human_correct = 1 THEN 1 ELSE 0 END)) / 
        COUNT(*) as accuracy,
        CASE 
            WHEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
                 SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END) > 0
            THEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) / 
                 (SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
                  SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END))
            ELSE 0 
        END as precision
    FROM test_sessions ts
    LEFT JOIN test_attempts ta ON ts.id = ta.session_id
    WHERE ta.human_validated = 1 AND ta.soft_deleted = 0
    GROUP BY ts.id, ts.title
    ORDER BY ts.started_at DESC;
    """
    
    # 3. Análise de latência
    """
    -- Sumário de latência por câmera
    SELECT 
        ta.camera_model,
        COUNT(*) as total_attempts,
        AVG(ta.total_latency_ms) as mean_latency_ms,
        MIN(ta.total_latency_ms) as min_latency_ms,
        MAX(ta.total_latency_ms) as max_latency_ms
    FROM test_attempts ta
    WHERE ta.total_latency_ms IS NOT NULL AND ta.soft_deleted = 0
    GROUP BY ta.camera_model
    ORDER BY mean_latency_ms;
    """

if __name__ == "__main__":
    print("Exemplo de integração do módulo de testes")
    print("=" * 50)
    
    # Mostra exemplos de uso
    integrate_with_existing_app()
    example_usage()
    example_analysis_queries()
    
    print("\n✅ Exemplos carregados com sucesso!")
    print("📚 Consulte o README.md para mais detalhes")
