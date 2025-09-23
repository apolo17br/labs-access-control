-- Consultas SQL para análise de métricas de reconhecimento facial
-- Execute estas queries para obter insights sobre o desempenho do sistema

-- =============================================================================
-- CONSULTAS DE MÉTRICAS BÁSICAS
-- =============================================================================

-- 1. Contagem de TP/FP/TN/FN por sessão
SELECT 
    ts.id as session_id,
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

-- 2. FMR e FNMR por sessão
SELECT 
    ts.id as session_id,
    ts.title as session_title,
    COUNT(*) as total_validated_attempts,
    -- FMR (False Match Rate) = FP / (FP + TN)
    CASE 
        WHEN SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END) + 
             SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 0 AND ta.human_correct = 1 THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END) / 
             (SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END) + 
              SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 0 AND ta.human_correct = 1 THEN 1 ELSE 0 END))
        ELSE 0 
    END as fmr,
    -- FNMR (False Non-Match Rate) = FN / (FN + TP)
    CASE 
        WHEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 0 AND ta.human_correct = 0 THEN 1 ELSE 0 END) + 
             SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 0 AND ta.human_correct = 0 THEN 1 ELSE 0 END) / 
             (SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 0 AND ta.human_correct = 0 THEN 1 ELSE 0 END) + 
              SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END))
        ELSE 0 
    END as fnmr
FROM test_sessions ts
LEFT JOIN test_attempts ta ON ts.id = ta.session_id
WHERE ta.human_validated = 1 AND ta.soft_deleted = 0
GROUP BY ts.id, ts.title
ORDER BY ts.started_at DESC;

-- 3. Precisão, Recall, F1 e Acurácia por sessão
SELECT 
    ts.id as session_id,
    ts.title as session_title,
    COUNT(*) as total_validated_attempts,
    SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) as tp,
    SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END) as fp,
    SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 0 AND ta.human_correct = 1 THEN 1 ELSE 0 END) as tn,
    SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 0 AND ta.human_correct = 0 THEN 1 ELSE 0 END) as fn,
    -- Acurácia = (TP + TN) / (TP + FP + TN + FN)
    (SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
     SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 0 AND ta.human_correct = 1 THEN 1 ELSE 0 END)) / 
    COUNT(*) as accuracy,
    -- Precisão = TP / (TP + FP)
    CASE 
        WHEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
             SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) / 
             (SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
              SUM(CASE WHEN ta.is_genuine = 0 AND ta.decision_accept = 1 AND ta.human_correct = 0 THEN 1 ELSE 0 END))
        ELSE 0 
    END as precision,
    -- Recall = TP / (TP + FN)
    CASE 
        WHEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
             SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 0 AND ta.human_correct = 0 THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) / 
             (SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 1 AND ta.human_correct = 1 THEN 1 ELSE 0 END) + 
              SUM(CASE WHEN ta.is_genuine = 1 AND ta.decision_accept = 0 AND ta.human_correct = 0 THEN 1 ELSE 0 END))
        ELSE 0 
    END as recall
FROM test_sessions ts
LEFT JOIN test_attempts ta ON ts.id = ta.session_id
WHERE ta.human_validated = 1 AND ta.soft_deleted = 0
GROUP BY ts.id, ts.title
ORDER BY ts.started_at DESC;

-- =============================================================================
-- CONSULTAS DE LATÊNCIA
-- =============================================================================

-- 4. Sumário de latência por câmera
SELECT 
    ta.camera_model,
    COUNT(*) as total_attempts,
    AVG(ta.total_latency_ms) as mean_latency_ms,
    -- Mediana (aproximada)
    (SELECT ta2.total_latency_ms 
     FROM test_attempts ta2 
     WHERE ta2.camera_model = ta.camera_model 
       AND ta2.total_latency_ms IS NOT NULL 
       AND ta2.soft_deleted = 0
     ORDER BY ta2.total_latency_ms 
     LIMIT 1 OFFSET (SELECT COUNT(*) FROM test_attempts ta3 WHERE ta3.camera_model = ta.camera_model AND ta3.total_latency_ms IS NOT NULL AND ta3.soft_deleted = 0) / 2) as median_latency_ms,
    -- P95 (aproximado)
    (SELECT ta2.total_latency_ms 
     FROM test_attempts ta2 
     WHERE ta2.camera_model = ta.camera_model 
       AND ta2.total_latency_ms IS NOT NULL 
       AND ta2.soft_deleted = 0
     ORDER BY ta2.total_latency_ms 
     LIMIT 1 OFFSET (SELECT FLOOR(COUNT(*) * 0.95) FROM test_attempts ta3 WHERE ta3.camera_model = ta.camera_model AND ta3.total_latency_ms IS NOT NULL AND ta3.soft_deleted = 0)) as p95_latency_ms,
    MIN(ta.total_latency_ms) as min_latency_ms,
    MAX(ta.total_latency_ms) as max_latency_ms
FROM test_attempts ta
WHERE ta.total_latency_ms IS NOT NULL AND ta.soft_deleted = 0
GROUP BY ta.camera_model
ORDER BY mean_latency_ms;

-- 5. Latência por etapa do pipeline
SELECT 
    'capture' as stage,
    COUNT(*) as attempts,
    AVG(ta.capture_latency_ms) as mean_latency_ms,
    MIN(ta.capture_latency_ms) as min_latency_ms,
    MAX(ta.capture_latency_ms) as max_latency_ms
FROM test_attempts ta
WHERE ta.capture_latency_ms IS NOT NULL AND ta.soft_deleted = 0

UNION ALL

SELECT 
    'preprocessing' as stage,
    COUNT(*) as attempts,
    AVG(ta.preprocessing_latency_ms) as mean_latency_ms,
    MIN(ta.preprocessing_latency_ms) as min_latency_ms,
    MAX(ta.preprocessing_latency_ms) as max_latency_ms
FROM test_attempts ta
WHERE ta.preprocessing_latency_ms IS NOT NULL AND ta.soft_deleted = 0

UNION ALL

SELECT 
    'inference' as stage,
    COUNT(*) as attempts,
    AVG(ta.inference_latency_ms) as mean_latency_ms,
    MIN(ta.inference_latency_ms) as min_latency_ms,
    MAX(ta.inference_latency_ms) as max_latency_ms
FROM test_attempts ta
WHERE ta.inference_latency_ms IS NOT NULL AND ta.soft_deleted = 0

UNION ALL

SELECT 
    'search' as stage,
    COUNT(*) as attempts,
    AVG(ta.search_latency_ms) as mean_latency_ms,
    MIN(ta.search_latency_ms) as min_latency_ms,
    MAX(ta.search_latency_ms) as max_latency_ms
FROM test_attempts ta
WHERE ta.search_latency_ms IS NOT NULL AND ta.soft_deleted = 0

UNION ALL

SELECT 
    'ui' as stage,
    COUNT(*) as attempts,
    AVG(ta.ui_latency_ms) as mean_latency_ms,
    MIN(ta.ui_latency_ms) as min_latency_ms,
    MAX(ta.ui_latency_ms) as max_latency_ms
FROM test_attempts ta
WHERE ta.ui_latency_ms IS NOT NULL AND ta.soft_deleted = 0

ORDER BY stage;

-- =============================================================================
-- CONSULTAS DE LIVENESS
-- =============================================================================

-- 6. Métricas de liveness (APCER, BPCER, ACER) para uma sessão
SELECT 
    ts.id as session_id,
    ts.title as session_title,
    COUNT(*) as total_liveness_attempts,
    SUM(CASE WHEN ta.attack_type != 'none' THEN 1 ELSE 0 END) as attack_attempts,
    SUM(CASE WHEN ta.attack_type = 'none' THEN 1 ELSE 0 END) as bona_fide_attempts,
    -- APCER = (ataques classificados como legítimos) / total de ataques
    CASE 
        WHEN SUM(CASE WHEN ta.attack_type != 'none' THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.attack_type != 'none' AND ta.liveness_decision = 1 THEN 1 ELSE 0 END) / 
             SUM(CASE WHEN ta.attack_type != 'none' THEN 1 ELSE 0 END)
        ELSE 0 
    END as apcer,
    -- BPCER = (legítimos classificados como ataques) / total de legítimos
    CASE 
        WHEN SUM(CASE WHEN ta.attack_type = 'none' THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.attack_type = 'none' AND ta.liveness_decision = 0 THEN 1 ELSE 0 END) / 
             SUM(CASE WHEN ta.attack_type = 'none' THEN 1 ELSE 0 END)
        ELSE 0 
    END as bpcer,
    -- ACER = (APCER + BPCER) / 2
    (CASE 
        WHEN SUM(CASE WHEN ta.attack_type != 'none' THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.attack_type != 'none' AND ta.liveness_decision = 1 THEN 1 ELSE 0 END) / 
             SUM(CASE WHEN ta.attack_type != 'none' THEN 1 ELSE 0 END)
        ELSE 0 
    END + 
    CASE 
        WHEN SUM(CASE WHEN ta.attack_type = 'none' THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.attack_type = 'none' AND ta.liveness_decision = 0 THEN 1 ELSE 0 END) / 
             SUM(CASE WHEN ta.attack_type = 'none' THEN 1 ELSE 0 END)
        ELSE 0 
    END) / 2 as acer
FROM test_sessions ts
LEFT JOIN test_attempts ta ON ts.id = ta.session_id
WHERE ta.liveness_score IS NOT NULL AND ta.soft_deleted = 0
GROUP BY ts.id, ts.title
ORDER BY ts.started_at DESC;

-- =============================================================================
-- CONSULTAS DE ANÁLISE POR CENÁRIO
-- =============================================================================

-- 7. Performance por tipo de pose
SELECT 
    ta.pose_type,
    COUNT(*) as total_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) as successful_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) / COUNT(*) as success_rate,
    AVG(ta.total_latency_ms) as mean_latency_ms,
    AVG(ta.similarity_score) as mean_similarity_score
FROM test_attempts ta
WHERE ta.soft_deleted = 0
GROUP BY ta.pose_type
ORDER BY success_rate DESC;

-- 8. Performance por tipo de fundo
SELECT 
    ta.background_type,
    COUNT(*) as total_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) as successful_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) / COUNT(*) as success_rate,
    AVG(ta.total_latency_ms) as mean_latency_ms,
    AVG(ta.similarity_score) as mean_similarity_score
FROM test_attempts ta
WHERE ta.soft_deleted = 0
GROUP BY ta.background_type
ORDER BY success_rate DESC;

-- 9. Performance por distância da câmera
SELECT 
    CASE 
        WHEN ta.distance_meters <= 0.5 THEN '0-0.5m'
        WHEN ta.distance_meters <= 1.0 THEN '0.5-1.0m'
        WHEN ta.distance_meters <= 1.5 THEN '1.0-1.5m'
        WHEN ta.distance_meters <= 2.0 THEN '1.5-2.0m'
        ELSE '2.0m+'
    END as distance_range,
    COUNT(*) as total_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) as successful_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) / COUNT(*) as success_rate,
    AVG(ta.total_latency_ms) as mean_latency_ms,
    AVG(ta.similarity_score) as mean_similarity_score
FROM test_attempts ta
WHERE ta.soft_deleted = 0 AND ta.distance_meters IS NOT NULL
GROUP BY distance_range
ORDER BY distance_range;

-- =============================================================================
-- CONSULTAS DE EXPORTAÇÃO
-- =============================================================================

-- 10. Exportação abrangente juntando tentativas, sessões e imagens
SELECT 
    ta.id as attempt_id,
    ts.id as session_id,
    ts.title as session_title,
    ts.operator_name,
    ts.started_at as session_started_at,
    ts.ended_at as session_ended_at,
    ti.relative_path as image_path,
    ti.width as image_width,
    ti.height as image_height,
    ta.claimed_identity,
    ta.true_identity,
    ta.is_genuine,
    ta.camera_model,
    ta.network_type,
    ta.resolution_width,
    ta.resolution_height,
    ta.fps,
    ta.codec,
    ta.distance_meters,
    ta.camera_height_cm,
    ta.illuminance_lux,
    ta.pose_type,
    ta.background_type,
    ta.occlusion_type,
    ta.headwear_type,
    ta.plurality,
    ta.threshold,
    ta.zoom,
    ta.tolerance_seconds,
    ta.similarity_score,
    ta.distance_score,
    ta.decision_accept,
    ta.top1_identity,
    ta.top1_score,
    ta.liveness_score,
    ta.liveness_decision,
    ta.attack_type,
    ta.capture_timestamp,
    ta.frame_ready_timestamp,
    ta.preprocessing_done_timestamp,
    ta.inference_done_timestamp,
    ta.comparison_done_timestamp,
    ta.final_decision_timestamp,
    ta.total_latency_ms,
    ta.capture_latency_ms,
    ta.transfer_latency_ms,
    ta.decode_latency_ms,
    ta.preprocessing_latency_ms,
    ta.inference_latency_ms,
    ta.search_latency_ms,
    ta.ui_latency_ms,
    ta.decision_in_tolerance,
    ta.time_to_recognition_after_tolerance_ms,
    ta.human_validated,
    ta.human_correct,
    ta.human_observations,
    ta.created_at as attempt_created_at
FROM test_attempts ta
JOIN test_sessions ts ON ta.session_id = ts.id
JOIN test_images ti ON ta.image_id = ti.id
WHERE ta.soft_deleted = 0
ORDER BY ta.created_at DESC;

-- =============================================================================
-- CONSULTAS DE ANÁLISE DE THRESHOLD
-- =============================================================================

-- 11. Análise de threshold para curva ROC (exemplo com threshold 0.5)
SELECT 
    ts.id as session_id,
    ts.title as session_title,
    COUNT(*) as total_attempts,
    -- Para threshold 0.5
    SUM(CASE WHEN ta.similarity_score >= 0.5 AND ta.is_genuine = 1 THEN 1 ELSE 0 END) as tp_at_05,
    SUM(CASE WHEN ta.similarity_score >= 0.5 AND ta.is_genuine = 0 THEN 1 ELSE 0 END) as fp_at_05,
    SUM(CASE WHEN ta.similarity_score < 0.5 AND ta.is_genuine = 0 THEN 1 ELSE 0 END) as tn_at_05,
    SUM(CASE WHEN ta.similarity_score < 0.5 AND ta.is_genuine = 1 THEN 1 ELSE 0 END) as fn_at_05,
    -- TPR = TP / (TP + FN)
    CASE 
        WHEN SUM(CASE WHEN ta.is_genuine = 1 THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.similarity_score >= 0.5 AND ta.is_genuine = 1 THEN 1 ELSE 0 END) / 
             SUM(CASE WHEN ta.is_genuine = 1 THEN 1 ELSE 0 END)
        ELSE 0 
    END as tpr_at_05,
    -- FPR = FP / (FP + TN)
    CASE 
        WHEN SUM(CASE WHEN ta.is_genuine = 0 THEN 1 ELSE 0 END) > 0
        THEN SUM(CASE WHEN ta.similarity_score >= 0.5 AND ta.is_genuine = 0 THEN 1 ELSE 0 END) / 
             SUM(CASE WHEN ta.is_genuine = 0 THEN 1 ELSE 0 END)
        ELSE 0 
    END as fpr_at_05
FROM test_sessions ts
LEFT JOIN test_attempts ta ON ts.id = ta.session_id
WHERE ta.human_validated = 1 AND ta.soft_deleted = 0
GROUP BY ts.id, ts.title
ORDER BY ts.started_at DESC;

-- =============================================================================
-- CONSULTAS DE MONITORAMENTO
-- =============================================================================

-- 12. Tentativas por dia (últimos 30 dias)
SELECT 
    DATE(ta.created_at) as date,
    COUNT(*) as total_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) as successful_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) / COUNT(*) as success_rate,
    AVG(ta.total_latency_ms) as mean_latency_ms
FROM test_attempts ta
WHERE ta.created_at >= DATE_SUB(NOW(), INTERVAL 30 DAY) 
  AND ta.soft_deleted = 0
GROUP BY DATE(ta.created_at)
ORDER BY date DESC;

-- 13. Top 10 identidades mais testadas
SELECT 
    ta.claimed_identity,
    COUNT(*) as total_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) as successful_attempts,
    SUM(CASE WHEN ta.decision_accept = 1 THEN 1 ELSE 0 END) / COUNT(*) as success_rate,
    AVG(ta.similarity_score) as mean_similarity_score
FROM test_attempts ta
WHERE ta.claimed_identity IS NOT NULL 
  AND ta.soft_deleted = 0
GROUP BY ta.claimed_identity
ORDER BY total_attempts DESC
LIMIT 10;

-- 14. Tentativas com maior latência
SELECT 
    ta.id as attempt_id,
    ts.title as session_title,
    ta.claimed_identity,
    ta.decision_accept,
    ta.total_latency_ms,
    ta.capture_latency_ms,
    ta.preprocessing_latency_ms,
    ta.inference_latency_ms,
    ta.search_latency_ms,
    ta.ui_latency_ms,
    ta.created_at
FROM test_attempts ta
JOIN test_sessions ts ON ta.session_id = ts.id
WHERE ta.total_latency_ms IS NOT NULL 
  AND ta.soft_deleted = 0
ORDER BY ta.total_latency_ms DESC
LIMIT 20;
