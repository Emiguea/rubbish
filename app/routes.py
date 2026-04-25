import os
import uuid
from datetime import datetime
from flask import Blueprint, render_template, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
from config import config
from app import db
from app.models import RecognitionRecord, ModelConfig
from app.classifier import classifier

main = Blueprint('main', __name__)
api = Blueprint('api', __name__)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS

def save_uploaded_file(file):
    if file.filename == '':
        return None
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(config.UPLOAD_FOLDER, unique_filename)
        file.save(filepath)
        return filepath
    return None

@main.route('/')
def index():
    return render_template('index.html')

@main.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(config.UPLOAD_FOLDER, filename)

@api.route('/classify', methods=['POST'])
def classify_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    filepath = save_uploaded_file(file)
    if not filepath:
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        result = classifier.predict(filepath)
        
        record = RecognitionRecord(
            image_path=filepath,
            predicted_class=result['class_name'],
            confidence=result['confidence'],
            processing_time=result['processing_time']
        )
        db.session.add(record)
        db.session.commit()
        
        result['record_id'] = record.id
        result['image_url'] = f'/uploads/{os.path.basename(filepath)}'
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': f'Classification failed: {str(e)}'}), 500

@api.route('/classify/base64', methods=['POST'])
def classify_base64():
    import base64
    
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data provided'}), 400
    
    try:
        image_data = data['image']
        
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        
        filename = f"{uuid.uuid4().hex}_camera_capture.jpg"
        filepath = os.path.join(config.UPLOAD_FOLDER, filename)
        
        with open(filepath, 'wb') as f:
            f.write(image_bytes)
        
        result = classifier.predict(filepath)
        
        record = RecognitionRecord(
            image_path=filepath,
            predicted_class=result['class_name'],
            confidence=result['confidence'],
            processing_time=result['processing_time']
        )
        db.session.add(record)
        db.session.commit()
        
        result['record_id'] = record.id
        result['image_url'] = f'/uploads/{filename}'
        
        return jsonify({
            'success': True,
            'data': result
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': f'Classification failed: {str(e)}'}), 500

@api.route('/history', methods=['GET'])
def get_history():
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 10, type=int)
    
    pagination = RecognitionRecord.query.order_by(
        RecognitionRecord.created_at.desc()
    ).paginate(page=page, per_page=per_page, error_out=False)
    
    records = [{
        'id': r.id,
        'image_url': f'/uploads/{os.path.basename(r.image_path)}',
        'predicted_class': r.predicted_class,
        'confidence': round(r.confidence * 100, 2),
        'processing_time': r.processing_time,
        'created_at': r.created_at.strftime('%Y-%m-%d %H:%M:%S')
    } for r in pagination.items]
    
    stats = {
        'total': pagination.total,
        'pages': pagination.pages,
        'current_page': page,
        'per_page': per_page,
        'has_next': pagination.has_next,
        'has_prev': pagination.has_prev
    }
    
    return jsonify({
        'success': True,
        'data': {
            'records': records,
            'stats': stats
        }
    })

@api.route('/history/<int:record_id>', methods=['GET'])
def get_record(record_id):
    record = RecognitionRecord.query.get_or_404(record_id)
    
    class_details = classifier.get_class_details(record.predicted_class)
    
    return jsonify({
        'success': True,
        'data': {
            'id': record.id,
            'image_url': f'/uploads/{os.path.basename(record.image_path)}',
            'predicted_class': record.predicted_class,
            'confidence': round(record.confidence * 100, 2),
            'processing_time': record.processing_time,
            'created_at': record.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            'class_details': class_details
        }
    })

@api.route('/history/<int:record_id>', methods=['DELETE'])
def delete_record(record_id):
    record = RecognitionRecord.query.get_or_404(record_id)
    
    try:
        if os.path.exists(record.image_path):
            os.remove(record.image_path)
    except:
        pass
    
    db.session.delete(record)
    db.session.commit()
    
    return jsonify({
        'success': True,
        'message': 'Record deleted successfully'
    })

@api.route('/classes', methods=['GET'])
def get_classes():
    classes = []
    for idx, info in config.GARBAGE_CLASSES.items():
        class_data = {
            'index': idx,
            'name': info['name'],
            'color': info['color'],
            'icon': info['icon'],
            'guide': config.CLASS_GUIDE.get(info['name'], {})
        }
        classes.append(class_data)
    
    return jsonify({
        'success': True,
        'data': classes
    })

@api.route('/stats', methods=['GET'])
def get_statistics():
    total_records = RecognitionRecord.query.count()
    
    from sqlalchemy import func
    class_stats = db.session.query(
        RecognitionRecord.predicted_class,
        func.count(RecognitionRecord.id).label('count')
    ).group_by(RecognitionRecord.predicted_class).all()
    
    class_distribution = {row.predicted_class: row.count for row in class_stats}
    
    from datetime import timedelta
    twenty_four_hours_ago = datetime.utcnow() - timedelta(hours=24)
    recent_records = RecognitionRecord.query.filter(
        RecognitionRecord.created_at >= twenty_four_hours_ago
    ).count()
    
    if total_records > 0:
        avg_confidence = db.session.query(
            func.avg(RecognitionRecord.confidence)
        ).scalar() or 0
    else:
        avg_confidence = 0
    
    return jsonify({
        'success': True,
        'data': {
            'total_records': total_records,
            'recent_24h': recent_records,
            'average_confidence': round(avg_confidence * 100, 2),
            'class_distribution': class_distribution
        }
    })
