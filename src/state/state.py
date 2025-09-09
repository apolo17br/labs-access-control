# src/state/state.py
from dataclasses import dataclass, field
from typing import Dict, List, Set, Any, Optional

@dataclass
class AppState:
    """
    Estado compartilhado da aplicação (substitui as variáveis globais do app.py).
    Acesse via: current_app.extensions["state"]
    """

    # === Controles de zoom/thresholds/flags ===
    zoom_factor: float = 1.0                 # era global_zoom_factor
    threshold_zoom: float = 0.7              # era global_threshold_zoom
    threshold_normal: float = 0.6            # era global_threshold_normal
    preprocess_with_zoom: bool = True        # era global_preprocess_with_zoom
    anti_spoofing_enabled: bool = False

    # === Tracking otimizado ===
    tracking_cache: Dict[str, Any] = field(default_factory=dict)  # era tracking_cache
    TRACKING_TIMEOUT: float = 2.0                                  # era TRACKING_TIMEOUT
    EMBEDDING_INTERVAL: float = 0.5                                # era EMBEDDING_INTERVAL
    last_embedding_time: Dict[str, float] = field(default_factory=dict)  # era last_embedding_time

    # === Eventos/controle de detecção ===
    recognized_events: List[Dict[str, Any]] = field(default_factory=list)  # era recognized_events
    user_detection_times: Dict[str, float] = field(default_factory=dict)   # era user_detection_times
    user_modal_triggered: Dict[str, bool] = field(default_factory=dict)    # era user_modal_triggered
    face_cache: Dict[str, Any] = field(default_factory=dict)               # era face_cache
    cache_threshold: float = 1.0                                           # era cache_threshold
    attendance_registered: Set[str] = field(default_factory=set)           # era attendance_registered

    # === Cache de banco/embeddings ===
    database_cache: Dict[str, Any] = field(default_factory=dict)           # era database_cache
    
    #=== Guarda a última imagem capturada ===
    last_captured_image: Optional[str] = None
