from typing import List, Optional
from datetime import datetime
import firebase_admin
from firebase_admin import credentials, firestore
from src.models.user import User, UserCreate, UserUpdate
from src.config.settings import FIREBASE_CONFIG

class UserService:
    def __init__(self):
        if not firebase_admin._apps:
            cred = credentials.Certificate(FIREBASE_CONFIG)
            firebase_admin.initialize_app(cred)
        self.db = firestore.client()
        self.users_ref = self.db.collection('users')

    def create_user(self, user_data: UserCreate) -> User:
        now = datetime.utcnow()
        user_dict = {
            'name': user_data.name,
            'email': user_data.email,
            'role': user_data.role,
            'face_encoding': user_data.face_encoding,
            'face_image_url': user_data.face_image_url,
            'created_at': now,
            'updated_at': now
        }
        
        doc_ref = self.users_ref.add(user_dict)
        user_dict['id'] = doc_ref[1].id
        return User(**user_dict)

    def get_user(self, user_id: str) -> Optional[User]:
        doc = self.users_ref.document(user_id).get()
        if not doc.exists:
            return None
        user_dict = doc.to_dict()
        user_dict['id'] = doc.id
        return User(**user_dict)

    def get_user_by_email(self, email: str) -> Optional[User]:
        docs = self.users_ref.where('email', '==', email).limit(1).stream()
        for doc in docs:
            user_dict = doc.to_dict()
            user_dict['id'] = doc.id
            return User(**user_dict)
        return None

    def update_user(self, user_id: str, user_data: UserUpdate) -> Optional[User]:
        doc_ref = self.users_ref.document(user_id)
        if not doc_ref.get().exists:
            return None
            
        update_data = {k: v for k, v in user_data.__dict__.items() if v is not None}
        update_data['updated_at'] = datetime.utcnow()
        
        doc_ref.update(update_data)
        return self.get_user(user_id)

    def delete_user(self, user_id: str) -> bool:
        doc_ref = self.users_ref.document(user_id)
        if not doc_ref.get().exists:
            return False
        doc_ref.delete()
        return True

    def list_users(self) -> List[User]:
        users = []
        for doc in self.users_ref.stream():
            user_dict = doc.to_dict()
            user_dict['id'] = doc.id
            users.append(User(**user_dict))
        return users 