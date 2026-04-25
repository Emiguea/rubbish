import os

def create_directories():
    dirs = [
        'app',
        'app/static',
        'app/static/css',
        'app/static/js',
        'app/static/img',
        'app/templates',
        'uploads',
        'models'
    ]
    
    for dir_name in dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)
            print(f"Created directory: {dir_name}")

if __name__ == '__main__':
    create_directories()
