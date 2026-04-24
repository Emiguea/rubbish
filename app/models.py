from datetime import datetime
from app import db

class RecognitionRecord(db.Model):
    __tablename__ = 'recognition_records'
    
    id = db.Column(db.Integer, primary_key=True)
    image_path = db.Column(db.String(255), nullable=False)
    predicted_class = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    processing_time = db.Column(db.Float, default=0.0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'image_path': self.image_path,
            'predicted_class': self.predicted_class,
            'confidence': round(self.confidence * 100, 2),
            'processing_time': self.processing_time,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S')
        }
    
    def __repr__(self):
        return f'<RecognitionRecord {self.id}: {self.predicted_class}>'

class ModelConfig(db.Model):
    __tablename__ = 'model_configs'
    
    id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(100), nullable=False)
    model_path = db.Column(db.String(255), nullable=True)
    num_classes = db.Column(db.Integer, default=4)
    image_size = db.Column(db.Integer, default=224)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'model_name': self.model_name,
            'model_path': self.model_path,
            'num_classes': self.num_classes,
            'image_size': self.image_size,
            'is_active': self.is_active,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            'updated_at': self.updated_at.strftime('%Y-%m-%d %H:%M:%S')
        }
    
    def __repr__(self):
        return f'<ModelConfig {self.model_name}>'
