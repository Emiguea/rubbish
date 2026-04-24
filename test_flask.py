import os
import sys

basedir = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, basedir)

print("=" * 60)
print("Testing Flask app configuration...")
print("=" * 60)
print()

from flask import Flask, render_template

templates_dir = os.path.join(basedir, 'app', 'templates')
static_dir = os.path.join(basedir, 'app', 'static')

print(f"Project root: {basedir}")
print(f"Templates dir: {templates_dir}")
print(f"Static dir: {static_dir}")
print()

print(f"Templates dir exists: {os.path.exists(templates_dir)}")
print(f"Static dir exists: {os.path.exists(static_dir)}")
print()

if os.path.exists(templates_dir):
    template_files = os.listdir(templates_dir)
    print(f"Template files: {template_files}")
print()

print("Creating Flask app with absolute paths...")
app = Flask(__name__, 
            static_folder=static_dir,
            template_folder=templates_dir)

print(f"App root_path: {app.root_path}")
print(f"App template_folder: {app.template_folder}")
print(f"App static_folder: {app.static_folder}")
print()

@app.route('/')
def index():
    try:
        return render_template('index.html')
    except Exception as e:
        return f"Template error: {type(e).__name__}: {e}"

print("Testing template rendering...")
with app.test_client() as client:
    response = client.get('/')
    print(f"Response status: {response.status_code}")
    if response.status_code == 200:
        print("SUCCESS: Template found and rendered!")
        content = response.data.decode('utf-8')
        if '智能垃圾分类' in content:
            print("SUCCESS: Correct template content found!")
        else:
            print(f"Content preview: {content[:200]}...")
    else:
        print(f"Response: {response.data.decode('utf-8')}")
