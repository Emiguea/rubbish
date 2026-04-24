import os
import sys
from app import create_app

app = create_app()

if __name__ == '__main__':
    print("=" * 60)
    print("      智能垃圾分类识别平台")
    print("=" * 60)
    print()
    print("【功能说明】")
    print("  - 图片上传：支持本地图片拖拽或点击上传")
    print("  - 摄像头：实时摄像头拍照识别")
    print("  - 识别记录：查看历史识别记录和统计")
    print("  - 分类指南：了解4大类垃圾的投放指引")
    print()
    print("【技术架构】")
    print("  - 框架: PyTorch + ResNet50")
    print("  - 后端: Flask")
    print("  - 数据库: SQLite")
    print("  - 前端: HTML5 + CSS3 + JavaScript")
    print()
    print("=" * 60)
    print("正在启动服务器...")
    print("=" * 60)
    print()
    
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'True').lower() == 'true'
    
    app.run(host='0.0.0.0', port=port, debug=debug, threaded=True)
