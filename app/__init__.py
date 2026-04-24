from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_cors import CORS
from config import config

db = SQLAlchemy()

def create_app(config_class=config):
    app = Flask(__name__, 
                static_folder='app/static',
                template_folder='app/templates')
    app.config.from_object(config_class)
    
    CORS(app)
    db.init_app(app)
    
    from app.routes import main, api
    app.register_blueprint(main)
    app.register_blueprint(api, url_prefix='/api')
    
    with app.app_context():
        db.create_all()
    
    return app
