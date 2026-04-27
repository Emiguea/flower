import os
import sys
import time
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QListWidget, QListWidgetItem,
    QGroupBox, QSplitter, QScrollArea, QFrame,
    QFileDialog, QMessageBox, QStatusBar, QToolBar,
    QAction, QTabWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QProgressBar, QComboBox, QSpinBox,
    QDateEdit, QCheckBox, QGridLayout, QSizePolicy
)
from PyQt5.QtGui import QPixmap, QIcon, QFont, QColor
from PyQt5.QtCore import Qt, QSize, QTimer, QDate, pyqtSignal, QThread
from PIL import Image
import torch

from utils.data_loader import preprocess_single_image
from models.flower_classifier import load_model
from utils.database import RecognitionDatabase


@dataclass
class AppConfig:
    image_size: int = 224
    num_classes: int = 102
    class_names: List[str] = field(default_factory=list)
    checkpoint_path: str = ""
    database_path: str = ""
    
    def __post_init__(self):
        if not self.class_names:
            self.class_names = [f"Class_{i}" for i in range(self.num_classes)]


class RecognitionThread(QThread):
    finished_signal = pyqtSignal(list)
    progress_signal = pyqtSignal(int, int)
    error_signal = pyqtSignal(str)
    
    def __init__(
        self, 
        model, 
        image_paths: List[str], 
        device,
        image_size: int = 224
    ):
        super().__init__()
        self.model = model
        self.image_paths = image_paths
        self.device = device
        self.image_size = image_size
    
    def run(self):
        results = []
        total = len(self.image_paths)
        
        for idx, img_path in enumerate(self.image_paths):
            try:
                self.progress_signal.emit(idx + 1, total)
                
                image_tensor = preprocess_single_image(img_path, image_size=self.image_size)
                if image_tensor is None:
                    results.append({
                        'image_path': img_path,
                        'success': False,
                        'error': 'Failed to load image'
                    })
                    continue
                
                image_tensor = image_tensor.to(self.device)
                
                start_time = time.time()
                top_results = self.model.predict(image_tensor, top_k=3)
                inference_time = (time.time() - start_time) * 1000
                
                results.append({
                    'image_path': img_path,
                    'success': True,
                    'top_results': top_results[0],
                    'inference_time_ms': inference_time
                })
                
            except Exception as e:
                results.append({
                    'image_path': img_path,
                    'success': False,
                    'error': str(e)
                })
        
        self.finished_signal.emit(results)


class ImageDisplayWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.current_image_path = None
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 300)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 2px dashed #aaa;
                border-radius: 5px;
                background-color: #f8f8f8;
            }
        """)
        self.image_label.setText("请选择图片进行识别")
        
        self.info_label = QLabel()
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("color: #666; font-size: 12px;")
        
        layout.addWidget(self.image_label)
        layout.addWidget(self.info_label)
    
    def display_image(self, image_path: str, max_size: QSize = QSize(400, 350)):
        if not os.path.exists(image_path):
            self.image_label.setText("图片不存在")
            return
        
        self.current_image_path = image_path
        
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            self.image_label.setText("无法加载图片")
            return
        
        scaled_pixmap = pixmap.scaled(
            max_size,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.image_label.setPixmap(scaled_pixmap)
        self.info_label.setText(f"原始尺寸: {pixmap.width()} x {pixmap.height()}")
    
    def clear(self):
        self.image_label.clear()
        self.image_label.setText("请选择图片进行识别")
        self.info_label.clear()
        self.current_image_path = None


class ResultsDisplayWidget(QWidget):
    def __init__(self):
        super().__init__()
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        title_label = QLabel("识别结果")
        title_label.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        layout.addWidget(title_label)
        
        self.top1_group = self._create_result_group("第一名 (Top-1)", 1)
        self.top2_group = self._create_result_group("第二名 (Top-2)", 2)
        self.top3_group = self._create_result_group("第三名 (Top-3)", 3)
        
        layout.addWidget(self.top1_group)
        layout.addWidget(self.top2_group)
        layout.addWidget(self.top3_group)
        
        self.details_label = QLabel()
        self.details_label.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self.details_label)
        
        layout.addStretch()
    
    def _create_result_group(self, title: str, rank: int) -> QGroupBox:
        group = QGroupBox(title)
        group.setStyleSheet(f"""
            QGroupBox {{
                font-weight: bold;
                border: 1px solid #ddd;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px;
            }}
        """)
        
        layout = QGridLayout(group)
        
        name_label = QLabel("花卉名称:")
        name_label.setStyleSheet("font-weight: normal;")
        self.__setattr__(f'top{rank}_name_label', QLabel("-"))
        self.__getattribute__(f'top{rank}_name_label').setStyleSheet("font-weight: bold; color: #2c3e50; font-size: 13px;")
        
        conf_label = QLabel("置信度:")
        conf_label.setStyleSheet("font-weight: normal;")
        self.__setattr__(f'top{rank}_conf_label', QLabel("-"))
        self.__getattribute__(f'top{rank}_conf_label').setStyleSheet("font-size: 12px;")
        
        self.__setattr__(f'top{rank}_progress', QProgressBar())
        self.__getattribute__(f'top{rank}_progress').setRange(0, 100)
        self.__getattribute__(f'top{rank}_progress').setStyleSheet(f"""
            QProgressBar {{
                border: none;
                border-radius: 3px;
                text-align: center;
                background-color: #ecf0f1;
            }}
            QProgressBar::chunk {{
                border-radius: 3px;
                background-color: {'#27ae60' if rank == 1 else '#f39c12' if rank == 2 else '#3498db'};
            }}
        """)
        
        layout.addWidget(name_label, 0, 0)
        layout.addWidget(self.__getattribute__(f'top{rank}_name_label'), 0, 1)
        layout.addWidget(conf_label, 1, 0)
        layout.addWidget(self.__getattribute__(f'top{rank}_conf_label'), 1, 1)
        layout.addWidget(self.__getattribute__(f'top{rank}_progress'), 2, 0, 1, 2)
        
        return group
    
    def set_results(self, top_results: List[Dict], inference_time_ms: Optional[float] = None):
        for i in range(1, 4):
            if len(top_results) >= i:
                result = top_results[i - 1]
                class_name = result.get('class_name', '-')
                confidence = result.get('confidence', 0)
                
                self.__getattribute__(f'top{i}_name_label').setText(class_name)
                self.__getattribute__(f'top{i}_conf_label').setText(f"{confidence:.2%}")
                self.__getattribute__(f'top{i}_progress').setValue(int(confidence * 100))
            else:
                self.__getattribute__(f'top{i}_name_label').setText("-")
                self.__getattribute__(f'top{i}_conf_label').setText("-")
                self.__getattribute__(f'top{i}_progress').setValue(0)
        
        if inference_time_ms is not None:
            self.details_label.setText(f"推理时间: {inference_time_ms:.2f} ms")
        else:
            self.details_label.clear()
    
    def clear(self):
        for i in range(1, 4):
            self.__getattribute__(f'top{i}_name_label').setText("-")
            self.__getattribute__(f'top{i}_conf_label').setText("-")
            self.__getattribute__(f'top{i}_progress').setValue(0)
        self.details_label.clear()


class HistoryWidget(QWidget):
    def __init__(self, database: RecognitionDatabase):
        super().__init__()
        self.database = database
        self.current_offset = 0
        self.page_size = 20
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        filter_group = QGroupBox("筛选条件")
        filter_layout = QHBoxLayout(filter_group)
        
        filter_layout.addWidget(QLabel("花卉名称:"))
        self.class_combo = QComboBox()
        self.class_combo.setEditable(True)
        self.class_combo.setMinimumWidth(150)
        self._refresh_class_combo()
        filter_layout.addWidget(self.class_combo)
        
        filter_layout.addWidget(QLabel("最低置信度:"))
        self.min_conf_spin = QSpinBox()
        self.min_conf_spin.setRange(0, 100)
        self.min_conf_spin.setValue(0)
        self.min_conf_spin.setSuffix("%")
        filter_layout.addWidget(self.min_conf_spin)
        
        filter_layout.addWidget(QLabel("开始日期:"))
        self.start_date = QDateEdit()
        self.start_date.setCalendarPopup(True)
        self.start_date.setDate(QDate.currentDate().addDays(-30))
        filter_layout.addWidget(self.start_date)
        
        filter_layout.addWidget(QLabel("结束日期:"))
        self.end_date = QDateEdit()
        self.end_date.setCalendarPopup(True)
        self.end_date.setDate(QDate.currentDate())
        filter_layout.addWidget(self.end_date)
        
        self.search_btn = QPushButton("搜索")
        self.search_btn.clicked.connect(self.refresh_history)
        filter_layout.addWidget(self.search_btn)
        
        self.reset_btn = QPushButton("重置")
        self.reset_btn.clicked.connect(self.reset_filters)
        filter_layout.addWidget(self.reset_btn)
        
        filter_layout.addStretch()
        
        layout.addWidget(filter_group)
        
        self.history_table = QTableWidget()
        self.history_table.setColumnCount(7)
        self.history_table.setHorizontalHeaderLabels([
            "ID", "图片路径", "识别时间", "Top-1名称", "Top-1置信度", "Top-2名称", "Top-3名称"
        ])
        
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        header.setSectionResizeMode(3, QHeaderView.Fixed)
        header.setSectionResizeMode(4, QHeaderView.Fixed)
        header.setSectionResizeMode(5, QHeaderView.Fixed)
        header.setSectionResizeMode(6, QHeaderView.Fixed)
        
        self.history_table.setColumnWidth(0, 50)
        self.history_table.setColumnWidth(2, 150)
        self.history_table.setColumnWidth(3, 120)
        self.history_table.setColumnWidth(4, 80)
        self.history_table.setColumnWidth(5, 120)
        self.history_table.setColumnWidth(6, 120)
        
        self.history_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.history_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.history_table.setAlternatingRowColors(True)
        
        layout.addWidget(self.history_table)
        
        nav_layout = QHBoxLayout()
        
        self.prev_btn = QPushButton("上一页")
        self.prev_btn.clicked.connect(self.prev_page)
        nav_layout.addWidget(self.prev_btn)
        
        self.page_label = QLabel("第 0 页 / 共 0 页")
        self.page_label.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.page_label)
        
        self.next_btn = QPushButton("下一页")
        self.next_btn.clicked.connect(self.next_page)
        nav_layout.addWidget(self.next_btn)
        
        self.delete_btn = QPushButton("删除选中")
        self.delete_btn.setStyleSheet("background-color: #e74c3c; color: white;")
        self.delete_btn.clicked.connect(self.delete_selected)
        nav_layout.addWidget(self.delete_btn)
        
        self.delete_all_btn = QPushButton("清空历史")
        self.delete_all_btn.setStyleSheet("background-color: #c0392b; color: white;")
        self.delete_all_btn.clicked.connect(self.delete_all)
        nav_layout.addWidget(self.delete_all_btn)
        
        nav_layout.addStretch()
        
        layout.addLayout(nav_layout)
        
        self.refresh_history()
    
    def _refresh_class_combo(self):
        unique_classes = self.database.get_unique_classes()
        self.class_combo.clear()
        self.class_combo.addItem("")
        self.class_combo.addItems(unique_classes)
    
    def _get_filter_params(self):
        class_name = self.class_combo.currentText().strip()
        
        start_dt = None
        if self.start_date.date().isValid():
            start_dt = datetime.combine(
                self.start_date.date().toPyDate(),
                datetime.min.time()
            )
        
        end_dt = None
        if self.end_date.date().isValid():
            end_dt = datetime.combine(
                self.end_date.date().toPyDate(),
                datetime.max.time()
            )
        
        min_conf = self.min_conf_spin.value() / 100.0 if self.min_conf_spin.value() > 0 else None
        
        return {
            'class_name': class_name if class_name else None,
            'start_date': start_dt,
            'end_date': end_dt,
            'min_confidence': min_conf
        }
    
    def refresh_history(self):
        self.current_offset = 0
        self._load_history()
    
    def _load_history(self):
        params = self._get_filter_params()
        
        total_count = self.database.get_history_count(**params)
        history = self.database.get_history(
            limit=self.page_size,
            offset=self.current_offset,
            **params
        )
        
        total_pages = (total_count + self.page_size - 1) // self.page_size
        current_page = (self.current_offset // self.page_size) + 1
        
        self.page_label.setText(f"第 {current_page} 页 / 共 {total_pages} 页")
        self.prev_btn.setEnabled(self.current_offset > 0)
        self.next_btn.setEnabled(self.current_offset + self.page_size < total_count)
        
        self.history_table.setRowCount(len(history))
        
        for row, record in enumerate(history):
            self.history_table.setItem(row, 0, QTableWidgetItem(str(record['id'])))
            self.history_table.setItem(row, 1, QTableWidgetItem(record['image_path']))
            self.history_table.setItem(row, 2, QTableWidgetItem(
                record['recognized_at'].replace('T', ' ') if record['recognized_at'] else ''
            ))
            self.history_table.setItem(row, 3, QTableWidgetItem(record['top1_class_name'] or '-'))
            self.history_table.setItem(row, 4, QTableWidgetItem(
                f"{record['top1_confidence']:.2%}" if record['top1_confidence'] is not None else '-'
            ))
            self.history_table.setItem(row, 5, QTableWidgetItem(record['top2_class_name'] or '-'))
            self.history_table.setItem(row, 6, QTableWidgetItem(record['top3_class_name'] or '-'))
            
            for col in range(self.history_table.columnCount()):
                item = self.history_table.item(row, col)
                if item:
                    item.setData(Qt.UserRole, record)
        
        self._refresh_class_combo()
    
    def prev_page(self):
        if self.current_offset >= self.page_size:
            self.current_offset -= self.page_size
            self._load_history()
    
    def next_page(self):
        self.current_offset += self.page_size
        self._load_history()
    
    def reset_filters(self):
        self.class_combo.setCurrentIndex(0)
        self.min_conf_spin.setValue(0)
        self.start_date.setDate(QDate.currentDate().addDays(-30))
        self.end_date.setDate(QDate.currentDate())
        self.refresh_history()
    
    def delete_selected(self):
        selected_rows = set()
        for item in self.history_table.selectedItems():
            selected_rows.add(item.row())
        
        if not selected_rows:
            QMessageBox.information(self, "提示", "请先选择要删除的记录")
            return
        
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除选中的 {len(selected_rows)} 条记录吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            for row in selected_rows:
                item = self.history_table.item(row, 0)
                if item:
                    record = item.data(Qt.UserRole)
                    if record:
                        self.database.delete_record(record['id'])
            
            self.refresh_history()
            QMessageBox.information(self, "成功", "记录已删除")
    
    def delete_all(self):
        reply = QMessageBox.question(
            self, "确认清空",
            "确定要清空所有历史记录吗？此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            count = self.database.delete_all()
            self.refresh_history()
            QMessageBox.information(self, "成功", f"已清空 {count} 条记录")
    
    def get_selected_record(self) -> Optional[Dict]:
        current_row = self.history_table.currentRow()
        if current_row >= 0:
            item = self.history_table.item(current_row, 0)
            if item:
                return item.data(Qt.UserRole)
        return None


class StatsWidget(QWidget):
    def __init__(self, database: RecognitionDatabase):
        super().__init__()
        self.database = database
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        title_label = QLabel("识别统计")
        title_label.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        layout.addWidget(title_label)
        
        stats_group = QGroupBox("总体统计")
        stats_layout = QGridLayout(stats_group)
        
        self.total_count_label = self._create_stat_label("总识别次数", "0", "#2980b9")
        stats_layout.addWidget(self.total_count_label, 0, 0)
        
        self.avg_conf_label = self._create_stat_label("平均置信度", "0%", "#27ae60")
        stats_layout.addWidget(self.avg_conf_label, 0, 1)
        
        self.first_rec_label = self._create_stat_label("首次识别", "-", "#8e44ad")
        stats_layout.addWidget(self.first_rec_label, 1, 0)
        
        self.last_rec_label = self._create_stat_label("最近识别", "-", "#e67e22")
        stats_layout.addWidget(self.last_rec_label, 1, 1)
        
        layout.addWidget(stats_group)
        
        top_classes_group = QGroupBox("最常识别的花卉 (Top-10)")
        top_classes_layout = QVBoxLayout(top_classes_group)
        
        self.top_classes_table = QTableWidget()
        self.top_classes_table.setColumnCount(2)
        self.top_classes_table.setHorizontalHeaderLabels(["花卉名称", "识别次数"])
        self.top_classes_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.top_classes_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.top_classes_table.setColumnWidth(1, 100)
        self.top_classes_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.top_classes_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.top_classes_table.setAlternatingRowColors(True)
        
        top_classes_layout.addWidget(self.top_classes_table)
        
        layout.addWidget(top_classes_group)
        
        refresh_btn = QPushButton("刷新统计")
        refresh_btn.clicked.connect(self.refresh_stats)
        layout.addWidget(refresh_btn)
        
        layout.addStretch()
        
        self.refresh_stats()
    
    def _create_stat_label(self, title: str, value: str, color: str) -> QLabel:
        label = QLabel(f"<b>{title}</b><br><span style='font-size: 18px; color: {color};'>{value}</span>")
        label.setStyleSheet(f"""
            QLabel {{
                background-color: #f8f9fa;
                border: 1px solid #dee2e6;
                border-radius: 5px;
                padding: 10px;
            }}
        """)
        return label
    
    def refresh_stats(self):
        stats = self.database.get_statistics()
        
        self.total_count_label.setText(
            f"<b>总识别次数</b><br><span style='font-size: 18px; color: #2980b9;'>{stats['total_recognitions']}</span>"
        )
        self.avg_conf_label.setText(
            f"<b>平均置信度</b><br><span style='font-size: 18px; color: #27ae60;'>{stats['average_confidence']:.2%}</span>"
        )
        self.first_rec_label.setText(
            f"<b>首次识别</b><br><span style='font-size: 14px; color: #8e44ad;'>{stats['first_recognition'] or '-'}</span>"
        )
        self.last_rec_label.setText(
            f"<b>最近识别</b><br><span style='font-size: 14px; color: #e67e22;'>{stats['last_recognition'] or '-'}</span>"
        )
        
        top_classes = stats['top_classes']
        self.top_classes_table.setRowCount(len(top_classes))
        
        for row, cls in enumerate(top_classes):
            self.top_classes_table.setItem(row, 0, QTableWidgetItem(cls['class_name']))
            self.top_classes_table.setItem(row, 1, QTableWidgetItem(str(cls['count'])))


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig):
        super().__init__()
        
        self.app_config = config
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.database = RecognitionDatabase(config.database_path)
        self.current_image_paths: List[str] = []
        self.recognition_thread = None
        
        self._init_ui()
        self._create_toolbar()
        self._create_statusbar()
        
        self.setWindowTitle("花卉分类识别系统")
        self.setMinimumSize(1200, 800)
        
        QTimer.singleShot(100, self._load_model)
    
    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        
        left_splitter = QSplitter(Qt.Vertical)
        
        self.image_list_widget = QListWidget()
        self.image_list_widget.setSelectionMode(QListWidget.SingleSelection)
        self.image_list_widget.setMaximumWidth(200)
        self.image_list_widget.itemClicked.connect(self._on_image_selected)
        self.image_list_widget.setStyleSheet("""
            QListWidget {
                border: 1px solid #ddd;
                background-color: #fafafa;
            }
            QListWidget::item {
                padding: 5px;
                border-bottom: 1px solid #eee;
            }
            QListWidget::item:selected {
                background-color: #3498db;
                color: white;
            }
        """)
        
        list_group = QGroupBox("图片列表")
        list_layout = QVBoxLayout(list_group)
        list_layout.addWidget(self.image_list_widget)
        
        list_btn_layout = QHBoxLayout()
        self.add_images_btn = QPushButton("添加图片")
        self.add_images_btn.clicked.connect(self._add_images)
        list_btn_layout.addWidget(self.add_images_btn)
        
        self.clear_list_btn = QPushButton("清空列表")
        self.clear_list_btn.clicked.connect(self._clear_image_list)
        list_btn_layout.addWidget(self.clear_list_btn)
        
        list_layout.addLayout(list_btn_layout)
        
        left_splitter.addWidget(list_group)
        
        main_layout.addWidget(left_splitter)
        
        self.tab_widget = QTabWidget()
        
        self.recognition_tab = QWidget()
        self._setup_recognition_tab()
        self.tab_widget.addTab(self.recognition_tab, "识别")
        
        self.history_tab = HistoryWidget(self.database)
        self.tab_widget.addTab(self.history_tab, "历史记录")
        
        self.stats_tab = StatsWidget(self.database)
        self.tab_widget.addTab(self.stats_tab, "统计")
        
        main_layout.addWidget(self.tab_widget)
        main_layout.setStretch(0, 1)
        main_layout.setStretch(1, 4)
    
    def _setup_recognition_tab(self):
        layout = QVBoxLayout(self.recognition_tab)
        
        splitter = QSplitter(Qt.Horizontal)
        
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        self.image_display = ImageDisplayWidget()
        left_layout.addWidget(self.image_display)
        
        btn_layout = QHBoxLayout()
        
        self.recognize_btn = QPushButton("开始识别")
        self.recognize_btn.setMinimumHeight(40)
        self.recognize_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #2ecc71;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.recognize_btn.clicked.connect(self._start_recognition)
        btn_layout.addWidget(self.recognize_btn)
        
        self.recognize_all_btn = QPushButton("识别全部")
        self.recognize_all_btn.setMinimumHeight(40)
        self.recognize_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:disabled {
                background-color: #95a5a6;
            }
        """)
        self.recognize_all_btn.clicked.connect(self._recognize_all)
        btn_layout.addWidget(self.recognize_all_btn)
        
        left_layout.addLayout(btn_layout)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)
        
        splitter.addWidget(left_widget)
        
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        self.results_display = ResultsDisplayWidget()
        right_layout.addWidget(self.results_display)
        
        splitter.addWidget(right_widget)
        
        splitter.setSizes([600, 400])
        
        layout.addWidget(splitter)
    
    def _create_toolbar(self):
        toolbar = self.addToolBar("主工具栏")
        toolbar.setMovable(False)
        
        open_action = QAction("添加图片", self)
        open_action.triggered.connect(self._add_images)
        toolbar.addAction(open_action)
        
        toolbar.addSeparator()
        
        recognize_action = QAction("识别选中", self)
        recognize_action.triggered.connect(self._start_recognition)
        toolbar.addAction(recognize_action)
        
        recognize_all_action = QAction("识别全部", self)
        recognize_all_action.triggered.connect(self._recognize_all)
        toolbar.addAction(recognize_all_action)
        
        toolbar.addSeparator()
        
        refresh_action = QAction("刷新历史", self)
        refresh_action.triggered.connect(self._refresh_history)
        toolbar.addAction(refresh_action)
        
        toolbar.addSeparator()
        
        about_action = QAction("关于", self)
        about_action.triggered.connect(self._show_about)
        toolbar.addAction(about_action)
    
    def _create_statusbar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(f"设备: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'} | 模型未加载")
    
    def _load_model(self):
        try:
            checkpoint_path = self.app_config.checkpoint_path
            
            if not os.path.exists(checkpoint_path):
                self.status_bar.showMessage("警告: 未找到训练好的模型，请先训练模型")
                QMessageBox.warning(self, "模型未找到", 
                    f"未找到训练好的模型文件:\n{checkpoint_path}\n\n"
                    f"请先运行训练脚本训练模型，或将训练好的模型放在上述路径。")
                return
            
            self.status_bar.showMessage("正在加载模型...")
            
            self.model = load_model(
                checkpoint_path, 
                num_classes=self.app_config.num_classes,
                device=self.device,
                class_names=self.app_config.class_names,
                image_size=self.app_config.image_size
            )
            
            self.status_bar.showMessage(f"设备: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'} | 模型已加载")
            
        except Exception as e:
            self.status_bar.showMessage(f"模型加载失败: {str(e)}")
            QMessageBox.critical(self, "错误", f"加载模型时出错:\n{str(e)}")
    
    def _add_images(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFiles)
        file_dialog.setNameFilter("图片文件 (*.png *.jpg *.jpeg *.bmp *.gif)")
        
        if file_dialog.exec_():
            selected_files = file_dialog.selectedFiles()
            for file_path in selected_files:
                if file_path not in self.current_image_paths:
                    self.current_image_paths.append(file_path)
                    item = QListWidgetItem(os.path.basename(file_path))
                    item.setData(Qt.UserRole, file_path)
                    self.image_list_widget.addItem(item)
            
            self.status_bar.showMessage(f"已添加 {len(selected_files)} 张图片")
    
    def _clear_image_list(self):
        self.current_image_paths.clear()
        self.image_list_widget.clear()
        self.image_display.clear()
        self.results_display.clear()
        self.status_bar.showMessage("图片列表已清空")
    
    def _on_image_selected(self, item):
        image_path = item.data(Qt.UserRole)
        self.image_display.display_image(image_path)
        self.results_display.clear()
    
    def _start_recognition(self):
        if self.model is None:
            QMessageBox.warning(self, "错误", "模型未加载，请先加载模型")
            return
        
        current_item = self.image_list_widget.currentItem()
        if current_item is None:
            if self.current_image_paths:
                current_item = self.image_list_widget.item(0)
            else:
                QMessageBox.warning(self, "提示", "请先添加图片")
                return
        
        image_path = current_item.data(Qt.UserRole)
        self._recognize_single_image(image_path)
    
    def _recognize_single_image(self, image_path: str):
        if self.model is None:
            return
        
        try:
            self.status_bar.showMessage("正在识别...")
            self.recognize_btn.setEnabled(False)
            self.recognize_all_btn.setEnabled(False)
            
            image_tensor = preprocess_single_image(image_path, image_size=self.app_config.image_size)
            if image_tensor is None:
                QMessageBox.warning(self, "错误", f"无法加载图片: {image_path}")
                return
            
            image_tensor = image_tensor.to(self.device)
            
            start_time = time.time()
            top_results = self.model.predict(image_tensor, top_k=3)
            inference_time = (time.time() - start_time) * 1000
            
            self.image_display.display_image(image_path)
            self.results_display.set_results(top_results[0], inference_time)
            
            try:
                self.database.add_recognition(
                    image_path=image_path,
                    top_results=top_results[0],
                    inference_time_ms=inference_time
                )
            except Exception as e:
                print(f"保存记录到数据库失败: {e}")
            
            self.status_bar.showMessage(f"识别完成 - 推理时间: {inference_time:.2f} ms")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"识别过程中出错:\n{str(e)}")
            self.status_bar.showMessage(f"识别失败: {str(e)}")
        finally:
            self.recognize_btn.setEnabled(True)
            self.recognize_all_btn.setEnabled(True)
    
    def _recognize_all(self):
        if self.model is None:
            QMessageBox.warning(self, "错误", "模型未加载，请先加载模型")
            return
        
        if not self.current_image_paths:
            QMessageBox.warning(self, "提示", "请先添加图片")
            return
        
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(self.current_image_paths))
        self.progress_bar.setValue(0)
        
        self.recognize_btn.setEnabled(False)
        self.recognize_all_btn.setEnabled(False)
        
        self.recognition_thread = RecognitionThread(
            self.model, 
            self.current_image_paths, 
            self.device,
            image_size=self.app_config.image_size
        )
        self.recognition_thread.progress_signal.connect(self._on_recognition_progress)
        self.recognition_thread.finished_signal.connect(self._on_recognition_finished)
        self.recognition_thread.error_signal.connect(self._on_recognition_error)
        
        self.status_bar.showMessage("正在批量识别...")
        self.recognition_thread.start()
    
    def _on_recognition_progress(self, current: int, total: int):
        self.progress_bar.setValue(current)
        self.status_bar.showMessage(f"正在识别: {current}/{total}")
    
    def _on_recognition_finished(self, results: List[Dict]):
        success_count = 0
        for result in results:
            if result['success']:
                success_count += 1
                try:
                    self.database.add_recognition(
                        image_path=result['image_path'],
                        top_results=result['top_results'],
                        inference_time_ms=result.get('inference_time_ms')
                    )
                except Exception as e:
                    print(f"保存记录失败: {e}")
        
        self.progress_bar.setVisible(False)
        self.recognize_btn.setEnabled(True)
        self.recognize_all_btn.setEnabled(True)
        
        self._refresh_history()
        
        QMessageBox.information(self, "批量识别完成", 
            f"共识别 {len(results)} 张图片\n"
            f"成功: {success_count} 张\n"
            f"失败: {len(results) - success_count} 张")
        
        self.status_bar.showMessage(f"批量识别完成 - 成功: {success_count}/{len(results)}")
    
    def _on_recognition_error(self, error: str):
        QMessageBox.critical(self, "错误", f"识别过程中出错:\n{error}")
        self.progress_bar.setVisible(False)
        self.recognize_btn.setEnabled(True)
        self.recognize_all_btn.setEnabled(True)
        self.status_bar.showMessage(f"识别失败: {error}")
    
    def _refresh_history(self):
        self.history_tab.refresh_history()
        self.stats_tab.refresh_stats()
    
    def _show_about(self):
        QMessageBox.about(self, "关于", 
            "<h2>花卉分类识别系统</h2>"
            "<p>版本: 1.0</p>"
            "<p>基于 EfficientNet-B0 的花卉分类识别系统</p>"
            "<h3>功能特性:</h3>"
            "<ul>"
            "<li>批量图片导入</li>"
            "<li>花卉品种识别与置信度展示</li>"
            "<li>Top-3 候选结果输出</li>"
            "<li>历史记录回溯</li>"
            "</ul>"
            "<h3>技术栈:</h3>"
            "<ul>"
            "<li>Python + PyQt5</li>"
            "<li>EfficientNet-B0</li>"
            "<li>PyTorch</li>"
            "<li>SQLite</li>"
            "</ul>"
        )
