import os
import sys

basedir = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, basedir)

from flask import Flask, render_template

templates_dir = os.path.join(basedir, 'app', 'templates')
static_dir = os.path.join(basedir, 'app', 'static')

print("=" * 60)
print("Testing Flask Template Rendering")
print("=" * 60)
print()
print(f"Project root: {basedir}")
print(f"Templates dir: {templates_dir}")
print(f"Static dir: {static_dir}")
print()
print(f"Templates exists: {os.path.exists(templates_dir)}")
print(f"Static exists: {os.path.exists(static_dir)}")
print()

if os.path.exists(templates_dir):
    files = os.listdir(templates_dir)
    print(f"Template files: {files}")
    for f in files:
        fpath = os.path.join(templates_dir, f)
        print(f"  - {f} (size: {os.path.getsize(fpath)} bytes)")
print()

print("Creating Flask app...")
app = Flask(__name__,
            static_folder=static_dir,
            template_folder=templates_dir)

print(f"App config:")
print(f"  - root_path: {app.root_path}")
print(f"  - template_folder: {app.template_folder}")
print(f"  - static_folder: {app.static_folder}")
print()

@app.route('/')
def index():
    try:
        return render_template('index.html')
    except Exception as e:
        import traceback
        return f"""
        <h1>Template Error</h1>
        <p><strong>Type:</strong> {type(e).__name__}</p>
        <p><strong>Message:</strong> {e}</p>
        <pre>{traceback.format_exc()}</pre>
        """

print("Testing template rendering with test client...")
with app.test_client() as client:
    response = client.get('/')
    print(f"Response status code: {response.status_code}")
    
    content = response.data.decode('utf-8')
    
    if response.status_code == 200:
        if '智能垃圾分类' in content:
            print("SUCCESS: Template rendered correctly!")
            print(f"Content length: {len(content)} characters")
        else:
            print("WARNING: Template content might be incorrect")
            print("Content preview:")
            print(content[:500])
    else:
        print("ERROR: Request failed")
        print("Response:")
        print(content)

print()
print("=" * 60)
print("Test Complete")
print("=" * 60)
