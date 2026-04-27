import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont

from config import config
from gui.main_window import MainWindow, AppConfig


def create_app_config() -> AppConfig:
    checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, 'best_model.pth')
    database_path = config.DATABASE_PATH
    
    return AppConfig(
        image_size=config.IMAGE_SIZE,
        num_classes=config.NUM_CLASSES,
        class_names=config.CLASS_NAMES,
        checkpoint_path=checkpoint_path,
        database_path=database_path
    )


def main():
    app = QApplication(sys.argv)
    
    app.setStyle('Fusion')
    
    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)
    
    app_config = create_app_config()
    window = MainWindow(app_config)
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
