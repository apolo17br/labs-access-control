-- Esquema de banco de dados para módulo de instrumentação e testes
-- Execute estas queries para criar as tabelas necessárias

-- Tabela de identidades (opcional, se não tiver usuários)
CREATE TABLE IF NOT EXISTS test_identities (
    id VARCHAR(36) PRIMARY KEY,
    external_reference VARCHAR(255),
    display_name VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_external_ref (external_reference),
    INDEX idx_display_name (display_name)
);

-- Tabela de sessões de teste
CREATE TABLE IF NOT EXISTS test_sessions (
    id VARCHAR(36) PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    description TEXT,
    operator_name VARCHAR(255),
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    ended_at TIMESTAMP NULL,
    
    -- Parâmetros padrão da sessão
    camera_model VARCHAR(100),
    network_type ENUM('USB', 'LAN', 'Wi-Fi') DEFAULT 'USB',
    resolution_width INT,
    resolution_height INT,
    fps INT,
    codec VARCHAR(50),
    distance_meters DECIMAL(5,2),
    camera_height_cm INT,
    illuminance_lux INT,
    pose_type ENUM('frontal', 'perfil', 'angular', 'variado') DEFAULT 'frontal',
    background_type ENUM('uniforme', 'texturado', 'complexo', 'variado') DEFAULT 'uniforme',
    occlusion_type ENUM('nenhuma', 'parcial', 'total', 'variada') DEFAULT 'nenhuma',
    headwear_type ENUM('nenhum', 'boné', 'chapéu', 'peruca', 'variado') DEFAULT 'nenhum',
    plurality ENUM('individual', 'plural', 'variado') DEFAULT 'individual',
    
    -- Parâmetros de reconhecimento
    default_threshold DECIMAL(4,3) DEFAULT 0.600,
    default_zoom DECIMAL(4,2) DEFAULT 1.00,
    default_tolerance_seconds INT DEFAULT 0,
    
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    
    INDEX idx_operator (operator_name),
    INDEX idx_started_at (started_at),
    INDEX idx_ended_at (ended_at)
);

-- Tabela de imagens locais
CREATE TABLE IF NOT EXISTS test_images (
    id VARCHAR(36) PRIMARY KEY,
    relative_path VARCHAR(500) NOT NULL,
    width INT,
    height INT,
    file_size_bytes BIGINT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    INDEX idx_relative_path (relative_path),
    INDEX idx_created_at (created_at)
);

-- Tabela de tentativas de reconhecimento
CREATE TABLE IF NOT EXISTS test_attempts (
    id VARCHAR(36) PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL,
    image_id VARCHAR(36) NOT NULL,
    
    -- Identidades
    claimed_identity VARCHAR(255),
    true_identity VARCHAR(255),
    is_genuine BOOLEAN,
    
    -- Overrides de parâmetros (se diferentes da sessão)
    camera_model VARCHAR(100),
    network_type ENUM('USB', 'LAN', 'Wi-Fi'),
    resolution_width INT,
    resolution_height INT,
    fps INT,
    codec VARCHAR(50),
    distance_meters DECIMAL(5,2),
    camera_height_cm INT,
    illuminance_lux INT,
    pose_type ENUM('frontal', 'perfil', 'angular', 'variado'),
    background_type ENUM('uniforme', 'texturado', 'complexo', 'variado'),
    occlusion_type ENUM('nenhuma', 'parcial', 'total', 'variada'),
    headwear_type ENUM('nenhum', 'boné', 'chapéu', 'peruca', 'variado'),
    plurality ENUM('individual', 'plural', 'variado'),
    threshold DECIMAL(4,3),
    zoom DECIMAL(4,2),
    tolerance_seconds INT,
    
    -- Resultados do reconhecimento
    similarity_score DECIMAL(6,5),
    distance_score DECIMAL(6,5),
    decision_accept BOOLEAN,
    top1_identity VARCHAR(255),
    top1_score DECIMAL(6,5),
    liveness_score DECIMAL(6,5),
    liveness_decision BOOLEAN,
    attack_type ENUM('none', 'print', 'screen', 'replay', 'unknown') DEFAULT 'none',
    
    -- Timestamps do pipeline
    capture_timestamp TIMESTAMP,
    frame_ready_timestamp TIMESTAMP,
    preprocessing_done_timestamp TIMESTAMP,
    inference_done_timestamp TIMESTAMP,
    comparison_done_timestamp TIMESTAMP,
    final_decision_timestamp TIMESTAMP,
    
    -- Latências em milissegundos
    total_latency_ms INT,
    capture_latency_ms INT,
    transfer_latency_ms INT,
    decode_latency_ms INT,
    preprocessing_latency_ms INT,
    inference_latency_ms INT,
    search_latency_ms INT,
    ui_latency_ms INT,
    
    -- Mecânica de tolerância
    decision_in_tolerance BOOLEAN,
    time_to_recognition_after_tolerance_ms INT,
    
    -- Validação humana
    human_validated BOOLEAN DEFAULT FALSE,
    human_correct BOOLEAN,
    human_observations TEXT,
    
    -- Flags de exclusão
    soft_deleted BOOLEAN DEFAULT FALSE,
    deleted_at TIMESTAMP NULL,
    
    -- Timestamps
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    
    -- Chaves estrangeiras
    FOREIGN KEY (session_id) REFERENCES test_sessions(id) ON DELETE CASCADE,
    FOREIGN KEY (image_id) REFERENCES test_images(id) ON DELETE CASCADE,
    
    -- Índices para análise
    INDEX idx_session_id (session_id),
    INDEX idx_image_id (image_id),
    INDEX idx_claimed_identity (claimed_identity),
    INDEX idx_true_identity (true_identity),
    INDEX idx_is_genuine (is_genuine),
    INDEX idx_decision_accept (decision_accept),
    INDEX idx_created_at (created_at),
    INDEX idx_camera_model (camera_model),
    INDEX idx_network_type (network_type),
    INDEX idx_pose_type (pose_type),
    INDEX idx_background_type (background_type),
    INDEX idx_occlusion_type (occlusion_type),
    INDEX idx_headwear_type (headwear_type),
    INDEX idx_plurality (plurality),
    INDEX idx_attack_type (attack_type),
    INDEX idx_human_validated (human_validated),
    INDEX idx_soft_deleted (soft_deleted),
    
    -- Índices compostos para consultas complexas
    INDEX idx_session_decision (session_id, decision_accept),
    INDEX idx_session_genuine (session_id, is_genuine),
    INDEX idx_identity_decision (claimed_identity, decision_accept),
    INDEX idx_date_decision (created_at, decision_accept),
    INDEX idx_camera_decision (camera_model, decision_accept)
);

-- Tabela de configurações do módulo
CREATE TABLE IF NOT EXISTS test_module_config (
    id INT PRIMARY KEY AUTO_INCREMENT,
    config_key VARCHAR(100) UNIQUE NOT NULL,
    config_value TEXT,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

-- Inserir configurações padrão
INSERT IGNORE INTO test_module_config (config_key, config_value, description) VALUES
('module_enabled', 'true', 'Flag para ativar/desativar o módulo de testes'),
('base_directory', 'data/recognition_tests', 'Diretório base para armazenamento de imagens'),
('max_tolerance_seconds', '30', 'Tempo máximo de tolerância em segundos'),
('default_threshold', '0.600', 'Threshold padrão para reconhecimento'),
('default_zoom', '1.00', 'Zoom padrão'),
('max_file_size_mb', '10', 'Tamanho máximo de arquivo em MB'),
('allowed_extensions', 'jpg,jpeg,png', 'Extensões de arquivo permitidas'),
('auto_cleanup_days', '90', 'Dias para limpeza automática de arquivos antigos');
