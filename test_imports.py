import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Testing config...")
from config import config
print("config OK")

print("Testing preprocessor...")
from app.preprocessor import preprocessor
print("preprocessor OK")

print("Testing models...")
from app.models import RecognitionRecord, ModelConfig
print("models OK")

print("Testing classifier...")
from app.classifier import classifier
print("classifier OK")

print("\nAll tests passed!")
print("\nProject structure is ready.")
print("You can now run: python app.py")
