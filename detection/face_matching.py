import cv2
import dlib
import numpy as np
from deepface import DeepFace
import os

# import tensorflow as tf
from scipy.spatial.distance import cosine

from .anti_spoofing import AntiSpoofingDetector

# Inicializar detector anti-spoofing
anti_spoofing_detector = AntiSpoofingDetector()

# Path to the shape predictor file
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
datFile = os.path.join(current_dir, 'models', 'shape_predictor_68_face_landmarks.dat')
# Load the cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Load the detector and predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(datFile)

# # Load the model
# model = tf.keras.applications.ResNet50(weights='imagenet')


def detect_faces(img):
    '''The function `detect_faces` takes an image as input, converts it
    to grayscale, detects faces using a cascade classifier, and returns
    a list of coordinates representing the detected faces.
    
    Parameters
    ----------
    img
        The input image on which you want to detect faces.
    
    Returns
    -------
        a list of faces detected in the image.
    '''
    # Convert the image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Display the frame

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    # Convert numpy array to list of tuples
    faces_list = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    # Return the list of faces
    return faces_list


def align_face(img, face):
    '''The `align_face` function takes an image and a bounding box of a face as input, and aligns the face
    in the image based on the position of the eyes.
    
    Parameters
    ----------
    img
        The input image that contains the face you want to align. It should be in BGR format.
    face
        The "face" parameter is a list containing the coordinates and dimensions of the detected face in
    the image. It should have the format [x, y, width, height], where:
    
    Returns
    -------
        the aligned face image.
    
    '''
    # Convert the image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect facial landmarks
    rect = dlib.rectangle(
        int(face[0]), int(face[1]), int(face[0] + face[2]), int(face[1] + face[3])
    )
    shape = predictor(gray, rect)
    shape = np.array(
        [(shape.part(j).x, shape.part(j).y) for j in range(shape.num_parts)]
    )

    # Specify the size of the aligned face image
    desired_face_width = 256
    desired_face_height = desired_face_width

    # Specify the indexes of the facial landmarks
    # for the left eye and the right eye
    left_eye_landmarks = [36, 37, 38, 39, 40, 41]
    right_eye_landmarks = [42, 43, 44, 45, 46, 47]

    # Calculate the center of the left eye and the right eye
    left_eye_center = np.mean(shape[left_eye_landmarks], axis=0).astype(int)
    right_eye_center = np.mean(shape[right_eye_landmarks], axis=0).astype(int)

    # Calculate the angle between the eye centers
    dY = right_eye_center[1] - left_eye_center[1]
    dX = right_eye_center[0] - left_eye_center[0]
    angle = np.degrees(np.arctan2(dY, dX))

    # Calculate the scale of the new resulting image by taking the ratio of
    # the distance between eyes in the current image to the ratio of distance
    # between eyes in the desired image
    dist = np.sqrt((dX**2) + (dY**2))
    desired_dist = (
        desired_face_width * 0.27
    )  # The desired distance is set to be approximately 27% of the face width
    scale = desired_dist / dist

    # Calculate the center of the eyes
    eyes_center = (
        int((left_eye_center[0] + right_eye_center[0]) // 2),
        int((left_eye_center[1] + right_eye_center[1]) // 2),
    )

    # Get the rotation matrix for rotating and scaling the face
    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)

    # Update the translation component of the matrix
    tX = desired_face_width * 0.5
    tY = desired_face_height * 0.3
    M[0, 2] += tX - eyes_center[0]
    M[1, 2] += tY - eyes_center[1]

    # Apply the affine transformation
    (w, h) = (desired_face_width, desired_face_height)
    output = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC)

    return output


# def extract_features(face):
#     # Resize the face to 160x160 pixels as required by the FaceNet model
#     face_pixels = cv2.resize(face, (224, 224))

#     # Convert the face from BGR to RGB color format
#     face_pixels = face_pixels[:, :, ::-1]

#     # Scale pixel values
#     face_pixels = face_pixels.astype('float32')
#     mean, std = face_pixels.mean(), face_pixels.std()
#     face_pixels = (face_pixels - mean) / std

#     # Transform face into one sample
#     samples = np.expand_dims(face_pixels, axis=0)

#     # Make prediction to get embedding
#     yhat = model.predict(samples)

#     return yhat[0]


def extract_features(face, check_spoofing=True):
    """
    Extrai características faciais com verificação anti-spoofing opcional
    """
    try:
        # Verificação anti-spoofing rigorosa
        if check_spoofing:
            is_real, confidence, details = anti_spoofing_detector.detect_spoofing(face)
            
            if not is_real:
                print(f"🚨 SPOOFING DETECTADO!")
                print(f"Confidence: {confidence:.3f}")
                print(f"Detalhes: {details}")
                return None, {
                    "spoofing_detected": True,
                    "confidence": confidence,
                    "details": details
                }
            else:
                print(f"✅ Face real detectada. Confidence: {confidence:.3f}")
        
        # Se passou na verificação anti-spoofing, extrai embeddings
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        embedding_result = DeepFace.represent(face_rgb, model_name="Facenet")
        
        # CORREÇÃO: Tratamento correto do resultado do DeepFace
        if not embedding_result:
            print("Erro: Resultado vazio do DeepFace")
            return None, {
                "spoofing_detected": False,
                "confidence": confidence if check_spoofing else 1.0,
                "details": {"error": "Empty DeepFace result"}
            }
        
        # DeepFace.represent() retorna uma lista de dicionários
        if isinstance(embedding_result, list) and len(embedding_result) > 0:
            # Pega o primeiro resultado da lista
            first_result = embedding_result[0]
            if isinstance(first_result, dict) and "embedding" in first_result:
                embedding = first_result["embedding"]
            else:
                print(f"Erro: Formato inesperado do primeiro resultado: {type(first_result)}")
                return None, {
                    "spoofing_detected": False,
                    "confidence": confidence if check_spoofing else 1.0,
                    "details": {"error": f"Unexpected first result format: {type(first_result)}"}
                }
        else:
            print(f"Erro: Formato inesperado do resultado: {type(embedding_result)}")
            return None, {
                "spoofing_detected": False,
                "confidence": confidence if check_spoofing else 1.0,
                "details": {"error": f"Unexpected result format: {type(embedding_result)}"}
            }
        
        return embedding, {
            "spoofing_detected": False,
            "confidence": confidence if check_spoofing else 1.0,
            "details": details if check_spoofing else {}
        }
        
    except Exception as e:
        print(f"Erro ao extrair características faciais: {e}")
        import traceback
        print(traceback.format_exc())
        return None, {
            "spoofing_detected": False,
            "confidence": 0.0,
            "details": {"error": str(e)}
        }


def match_face(embedding, database, threshold=0.6):
    '''The function `match_face` takes an input face embedding and a database of face embeddings, and
    returns the name of the closest matching face in the database if the distance is below a certain
    threshold, otherwise it returns None.
    
    Parameters
    ----------
    embedding
        The embedding parameter is a numerical representation of a face. It is typically a vector of
    numbers that captures the unique features of a face.
    database
        The database parameter is a dictionary that contains the embeddings of known faces. The keys of the
    dictionary are the names of the individuals and the values are the corresponding embeddings.
    threshold
        The threshold parameter determines the maximum distance allowed for a match. If the distance
        between embeddings is less than this threshold, the faces are considered a match. Default is 0.6.
    
    Returns
    -------
        the name of the closest match in the database if the minimum distance is less than the threshold.
    Otherwise, it returns None.
    
    '''
    min_distance = 100  # Initialize min_distance with a large number
    match = None  # Initialize match with None

    # Loop over all faces in the database
    for name, db_embedding in database.items():
        # Calculate the cosine distance between the input
        # embedding and the database embedding
        distance = cosine(embedding, db_embedding)

        # If the distance is less than the min_distance, update
        # the min_distance and match
        if distance < min_distance:
            min_distance = distance
            match = name

    # If the min_distance is less than the threshold, return the match
    if min_distance < threshold:
        return match
    else:
        return None

def match_face_with_score(embedding, database, threshold=0.6):
    '''The function `match_face_with_score` takes an input face embedding and a database of face embeddings, and
    returns both the name of the closest matching face and the similarity score if the distance is below a certain
    threshold, otherwise it returns None and 0.0.
    
    Parameters
    ----------
    embedding
        The embedding parameter is a numerical representation of a face. It is typically a vector of
    numbers that captures the unique features of a face.
    database
        The database parameter is a dictionary that contains the embeddings of known faces. The keys of the
    dictionary are the names of the individuals and the values are the corresponding embeddings.
    threshold
        The threshold parameter determines the maximum distance allowed for a match. If the distance
        between embeddings is less than this threshold, the faces are considered a match. Default is 0.6.
    
    Returns
    -------
        tuple: (match_name, similarity_score) where match_name is the name of the closest match if found,
        otherwise None, and similarity_score is the similarity score (1 - distance) if found, otherwise 0.0.
    
    '''
    min_distance = 100  # Initialize min_distance with a large number
    match = None  # Initialize match with None

    # Loop over all faces in the database
    for name, db_embedding in database.items():
        # Calculate the cosine distance between the input
        # embedding and the database embedding
        distance = cosine(embedding, db_embedding)

        # If the distance is less than the min_distance, update
        # the min_distance and match
        if distance < min_distance:
            min_distance = distance
            match = name

    # If the min_distance is less than the threshold, return the match and score
    if min_distance < threshold:
        # Convert distance to similarity score (1 - distance)
        # Distance ranges from 0 to 2, so similarity ranges from 1 to -1
        # We normalize it to 0-1 range: (1 - distance) / 2 + 0.5
        similarity_score = max(0.0, min(1.0, (1 - min_distance) / 2 + 0.5))
        return match, similarity_score
    else:
        return None, 0.0