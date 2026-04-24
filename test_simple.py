import os
import sys

basedir = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, basedir)

from flask import Flask, render_template_string

templates_dir = os.path.join(basedir, 'app', 'templates')
static_dir = os.path.join(basedir, 'app', 'static')

print("=" * 60)
print("Minimal Flask Test")
print("=" * 60)
print()

template_file = os.path.join(templates_dir, 'index.html')
print(f"Checking template file: {template_file}")
print(f"File exists: {os.path.exists(template_file)}")

if os.path.exists(template_file):
    print(f"File size: {os.path.getsize(template_file)} bytes")
    with open(template_file, 'r', encoding='utf-8') as f:
        first_line = f.readline()
        print(f"First line: {first_line.strip()}")
print()

print("Creating Flask app with absolute paths...")
app = Flask(__name__,
            static_folder=static_dir,
            template_folder=templates_dir)

print(f"App root_path: {app.root_path}")
print(f"App template_folder: {app.template_folder}")
print(f"App static_folder: {app.static_folder}")
print()

SIMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>测试页面</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 50px; text-align: center; }
        h1 { color: #4CAF50; }
        .success { color: green; font-size: 1.2em; margin: 20px; }
        .info { color: #666; margin: 10px; }
    </style>
</head>
<body>
    <h1>🗑️ 智能垃圾分类识别平台</h1>
    <div class="success">✅ Flask 应用运行成功！</div>
    <div class="info">模板路径: {{ template_folder }}</div>
    <div class="info">静态文件路径: {{ static_folder }}</div>
    <div class="info">当前时间: {{ current_time }}</div>
    <hr>
    <h2>项目结构</h2>
    <ul style="text-align: left; max-width: 600px; margin: 0 auto;">
        <li><strong>run.py</strong> - 启动脚本（推荐使用）</li>
        <li><strong>app.py</strong> - 完整版启动脚本（需要 PyTorch）</li>
        <li><strong>app/templates/</strong> - HTML 模板</li>
        <li><strong>app/static/</strong> - CSS/JS 静态文件</li>
        <li><strong>app/classifier.py</strong> - 分类器（延迟加载 PyTorch）</li>
        <li><strong>app/routes.py</strong> - API 路由</li>
    </ul>
</body>
</html>
"""

@app.route('/')
def index():
    from datetime import datetime
    try:
        return render_template('index.html')
    except Exception as e:
        import traceback
        return render_template_string(SIMPLE_HTML,
            template_folder=app.template_folder,
            static_folder=app.static_folder,
            current_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )

if __name__ == '__main__':
    print("=" * 60)
    print("Starting minimal test server...")
    print("=" * 60)
    print()
    print("Open your browser and visit:")
    print("  http://127.0.0.1:5000")
    print()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
