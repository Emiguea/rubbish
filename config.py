import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'rubbish-classification-secret-key-2024'
    
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or \
        'sqlite:///' + os.path.join(BASE_DIR, 'garbage.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
    
    MODEL_CONFIG = {
        'model_name': 'resnet50',
        'image_size': 224,
        'num_classes': 4,
        'device': 'cpu',
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225]
    }
    
    MULTI_VIEW_CONFIG = {
        'enabled': True,
        'views': ['top_view', 'side_view', 'angle_45_view'],
        'view_names': {
            'top_view': '顶部俯视（垃圾桶视角）',
            'side_view': '侧面平视（投放口视角）',
            'angle_45_view': '45度斜拍（手持手机视角）'
        },
        'fusion_method': 'attention',
        'required_views': 3,
    }
    
    DEPTH_CONFIG = {
        'enabled': True,
        'use_rgbd': True,
        'depth_channels': 1,
        'depth_normalize': {'mean': [0.5], 'std': [0.5]},
        'hollow_detection': {
            'enabled': True,
            'depth_threshold': 0.3,
            'volume_ratio_threshold': 0.6
        },
        'volume_estimation': {
            'enabled': True,
            'unit': 'cubic_cm',
            'calibration_factor': 1.0
        }
    }
    
    GARBAGE_CLASSES = {
        0: {'name': '可回收物', 'color': '#4CAF50', 'icon': '♻️'},
        1: {'name': '有害垃圾', 'color': '#F44336', 'icon': '☠️'},
        2: {'name': '厨余垃圾', 'color': '#795548', 'icon': '🍎'},
        3: {'name': '其他垃圾', 'color': '#607D8B', 'icon': '🗑️'}
    }
    
    CLASS_GUIDE = {
        '可回收物': {
            'description': '适宜回收和资源利用的垃圾',
            'examples': ['纸类', '塑料', '玻璃', '金属', '织物'],
            'tips': '轻投轻放，清洁干燥，避免污染；废纸尽量平整；立体包装物请清空内容物，清洁后压扁投放；有尖锐边角的，应包裹后投放。'
        },
        '有害垃圾': {
            'description': '对人体健康或自然环境造成直接或潜在危害的垃圾',
            'examples': ['废电池', '废灯管', '废药品', '废油漆', '消毒剂'],
            'tips': '投放时请注意轻放；易破损的请连带包装或包裹后轻放；如易挥发，请密封后投放。'
        },
        '厨余垃圾': {
            'description': '日常生活产生的易腐性垃圾',
            'examples': ['剩菜剩饭', '瓜皮果核', '茶渣', '过期食品'],
            'tips': '纯流质的食物垃圾，如牛奶等，应直接倒进下水口；有包装物的厨余垃圾应将包装物去除后分类投放，包装物请投放到对应的可回收物或其他垃圾容器。'
        },
        '其他垃圾': {
            'description': '除上述垃圾之外的其他生活垃圾',
            'examples': ['餐巾纸', '尿不湿', '烟头', '陶瓷', '被污染的纸巾'],
            'tips': '尽量沥干水分；难以辨识类别的生活垃圾投入其他垃圾容器内。'
        }
    }

config = Config()
