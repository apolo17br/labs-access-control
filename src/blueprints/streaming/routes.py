#video_feed, real_time, video_feed_real_time, get_recognitions, release_camera
from . import streaming_bp  # importa o objeto criado no __init__.py

print("Acessou as rotas de 'streaming'")

@streaming_bp.route("/")
def home():
    return "OK - streaming"