"""
OCR AI - PyQt6 Desktop GUI
PDF OCR Processing with Progress Tracking and JSON Export
"""
import sys
import json
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar, QTextEdit,
    QComboBox, QGroupBox, QMessageBox, QFrame, QSplitter
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QFont, QIcon, QPalette, QColor


class ProcessingWorker(QThread):
    """Background worker for PDF processing"""
    progress = pyqtSignal(int, str)  # progress %, message
    finished = pyqtSignal(dict)  # result data
    error = pyqtSignal(str)  # error message
    
    def __init__(self, pdf_path: str, model_type: str):
        super().__init__()
        self.pdf_path = pdf_path
        self.model_type = model_type
    
    def run(self):
        """Run PDF processing in background thread"""
        try:
            # Import here to avoid circular imports
            import asyncio
            from app.services.model1_service import process_pdf_model1
            from app.services.model2_service import process_pdf_model2
            from app.services.hybrid_service import process_pdf_hybrid
            
            self.progress.emit(10, "PDFファイルを読み込んでいます...")
            
            # Read PDF file
            with open(self.pdf_path, 'rb') as f:
                pdf_bytes = f.read()
            
            self.progress.emit(20, f"{self.model_type}で処理中...")
            
            # Create new event loop for this thread
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            try:
                # Select processing function based on model type
                if self.model_type == "Model 1 (Hybrid Qwen)":
                    result = loop.run_until_complete(process_pdf_model1(pdf_bytes))
                elif self.model_type == "Model 2 (Hybrid DeepSeek+Qwen)":
                    result = loop.run_until_complete(process_pdf_model2(pdf_bytes))
                else:  # Hybrid
                    result = loop.run_until_complete(process_pdf_hybrid(pdf_bytes))
            finally:
                loop.close()
            
            self.progress.emit(90, "完了処理中...")
            
            # Convert result to dict
            result_dict = {
                "status": result.status.value if hasattr(result.status, 'value') else str(result.status),
                "data": result.data,
                "error": result.error,
                "metadata": {
                    "model_used": result.metadata.model_used if result.metadata else None,
                    "processing_time_seconds": result.metadata.processing_time_seconds if result.metadata else None,
                    "pages_processed": result.metadata.pages_processed if result.metadata else None,
                    "pdf_dpi": result.metadata.pdf_dpi if result.metadata else None
                } if result.metadata else None,
                "source_file": self.pdf_path,
                "processed_at": datetime.now().isoformat()
            }
            
            self.progress.emit(100, "完了!")
            self.finished.emit(result_dict)
            
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.pdf_path: Optional[str] = None
        self.result_data: Optional[dict] = None
        self.worker: Optional[ProcessingWorker] = None
        
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("OCR AI - PDF Data Extraction")
        self.setMinimumSize(900, 700)
        self.resize(1000, 800)
        
        # Apply dark theme
        self.apply_dark_theme()
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)
        
        # Header
        header_label = QLabel("🔍 OCR AI - PDFデータ抽出")
        header_label.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_label.setStyleSheet("color: #4FC3F7; margin-bottom: 10px;")
        main_layout.addWidget(header_label)
        
        # Subtitle
        subtitle_label = QLabel("AIによるPDFデータ抽出 • ハイブリッド Text/VLM 処理")
        subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle_label.setStyleSheet("color: #90A4AE; font-size: 12px;")
        main_layout.addWidget(subtitle_label)
        
        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setStyleSheet("background-color: #37474F;")
        main_layout.addWidget(separator)
        
        # File selection group
        file_group = QGroupBox("📁 PDFファイル選択")
        file_group.setFont(QFont("Segoe UI", 11))
        file_layout = QHBoxLayout(file_group)
        
        self.file_label = QLabel("ファイルが選択されていません...")
        self.file_label.setStyleSheet("""
            QLabel {
                background-color: #263238;
                padding: 12px;
                border-radius: 6px;
                color: #78909C;
                border: 1px dashed #37474F;
            }
        """)
        file_layout.addWidget(self.file_label, stretch=1)
        
        self.browse_btn = QPushButton("📂 ファイル選択")
        self.browse_btn.setMinimumWidth(120)
        self.browse_btn.clicked.connect(self.browse_file)
        self.browse_btn.setStyleSheet(self._get_button_style("#00BCD4"))
        file_layout.addWidget(self.browse_btn)
        
        main_layout.addWidget(file_group)
        
        # Processing options group
        options_group = QGroupBox("⚙️ 処理オプション")
        options_group.setFont(QFont("Segoe UI", 11))
        options_layout = QHBoxLayout(options_group)
        
        model_label = QLabel("モデル:")
        model_label.setStyleSheet("color: #B0BEC5;")
        options_layout.addWidget(model_label)
        
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "ハイブリッド (推奨)",
            "モデル1 (Hybrid Qwen)",
            "モデル2 (Hybrid DeepSeek+Qwen)"
        ])
        self.model_combo.setStyleSheet("""
            QComboBox {
                background-color: #263238;
                color: #ECEFF1;
                padding: 8px 12px;
                border-radius: 6px;
                border: 1px solid #37474F;
                min-width: 200px;
            }
            QComboBox:hover {
                border: 1px solid #00BCD4;
            }
            QComboBox::drop-down {
                border: none;
                padding-right: 10px;
            }
            QComboBox QAbstractItemView {
                background-color: #263238;
                color: #ECEFF1;
                selection-background-color: #00BCD4;
            }
        """)
        options_layout.addWidget(self.model_combo)
        options_layout.addStretch()
        
        self.process_btn = QPushButton("🚀 処理開始")
        self.process_btn.setMinimumWidth(160)
        self.process_btn.setEnabled(False)
        self.process_btn.clicked.connect(self.start_processing)
        self.process_btn.setStyleSheet(self._get_button_style("#4CAF50"))
        options_layout.addWidget(self.process_btn)
        
        main_layout.addWidget(options_group)
        
        # Progress group
        progress_group = QGroupBox("📊 進捗状況")
        progress_group.setFont(QFont("Segoe UI", 11))
        progress_layout = QVBoxLayout(progress_group)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: #263238;
                border-radius: 8px;
                height: 25px;
                text-align: center;
                color: #ECEFF1;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00BCD4, stop:1 #4CAF50);
                border-radius: 8px;
            }
        """)
        progress_layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("準備完了")
        self.status_label.setStyleSheet("color: #90A4AE; font-size: 12px;")
        progress_layout.addWidget(self.status_label)
        
        main_layout.addWidget(progress_group)
        
        # Result group
        result_group = QGroupBox("📋 結果")
        result_group.setFont(QFont("Segoe UI", 11))
        result_layout = QVBoxLayout(result_group)
        
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("処理結果がここに表示されます...")
        self.result_text.setStyleSheet("""
            QTextEdit {
                background-color: #1E272C;
                color: #B0BEC5;
                border: 1px solid #37474F;
                border-radius: 8px;
                padding: 10px;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 11px;
            }
        """)
        result_layout.addWidget(self.result_text)
        
        # Export buttons
        export_layout = QHBoxLayout()
        export_layout.addStretch()
        
        self.copy_btn = QPushButton("📋 コピー")
        self.copy_btn.setEnabled(False)
        self.copy_btn.clicked.connect(self.copy_result)
        self.copy_btn.setStyleSheet(self._get_button_style("#FF9800"))
        export_layout.addWidget(self.copy_btn)
        
        self.save_btn = QPushButton("💾 JSON保存")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setStyleSheet(self._get_button_style("#9C27B0"))
        export_layout.addWidget(self.save_btn)
        
        result_layout.addLayout(export_layout)
        
        main_layout.addWidget(result_group, stretch=1)
        
        # Footer
        footer_label = QLabel("OCR AI • ハイブリッドPDF抽出 • Text LLM + VLM フォールバック")
        footer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer_label.setStyleSheet("color: #546E7A; font-size: 10px;")
        main_layout.addWidget(footer_label)
    
    def _get_button_style(self, color: str) -> str:
        """Generate button style with specified color"""
        return f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 12px;
            }}
            QPushButton:hover {{
                background-color: {color}DD;
            }}
            QPushButton:pressed {{
                background-color: {color}AA;
            }}
            QPushButton:disabled {{
                background-color: #37474F;
                color: #78909C;
            }}
        """
    
    def apply_dark_theme(self):
        """Apply dark theme to the application"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1A237E;
            }
            QWidget {
                background-color: #0D1117;
                color: #ECEFF1;
            }
            QGroupBox {
                border: 1px solid #37474F;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 10px;
                background-color: #161B22;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 15px;
                padding: 0 8px;
                color: #4FC3F7;
            }
        """)
    
    def browse_file(self):
        """Open file dialog to select PDF"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "PDFファイルを選択",
            "",
            "PDF Files (*.pdf);;All Files (*)"
        )
        
        if file_path:
            self.pdf_path = file_path
            self.file_label.setText(file_path)
            self.file_label.setStyleSheet("""
                QLabel {
                    background-color: #263238;
                    padding: 12px;
                    border-radius: 6px;
                    color: #4CAF50;
                    border: 1px solid #4CAF50;
                }
            """)
            self.process_btn.setEnabled(True)
            self.reset_result()
    
    def reset_result(self):
        """Reset result display"""
        self.result_text.clear()
        self.result_data = None
        self.copy_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("準備完了")
    
    def start_processing(self):
        """Start PDF processing"""
        if not self.pdf_path:
            return
        
        # Disable buttons during processing
        self.process_btn.setEnabled(False)
        self.browse_btn.setEnabled(False)
        self.copy_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.result_text.clear()
        
        # Get selected model
        model_type = self.model_combo.currentText()
        
        # Create and start worker thread
        self.worker = ProcessingWorker(self.pdf_path, model_type)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.processing_finished)
        self.worker.error.connect(self.processing_error)
        self.worker.start()
    
    def update_progress(self, value: int, message: str):
        """Update progress bar and status"""
        self.progress_bar.setValue(value)
        self.status_label.setText(message)
    
    def processing_finished(self, result: dict):
        """Handle processing completion"""
        self.result_data = result
        
        # Format and display result
        formatted_json = json.dumps(result, indent=2, ensure_ascii=False)
        self.result_text.setPlainText(formatted_json)
        
        # Enable buttons
        self.process_btn.setEnabled(True)
        self.browse_btn.setEnabled(True)
        self.copy_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        
        # Show success message
        status = result.get("status", "unknown")
        if status == "success":
            self.status_label.setText("✅ 処理成功!")
            self.status_label.setStyleSheet("color: #4CAF50; font-size: 12px;")
        else:
            self.status_label.setText(f"⚠️ Status: {status}")
            self.status_label.setStyleSheet("color: #FF9800; font-size: 12px;")
    
    def processing_error(self, error_msg: str):
        """Handle processing error"""
        self.progress_bar.setValue(0)
        self.status_label.setText(f"❌ エラー: {error_msg}")
        self.status_label.setStyleSheet("color: #F44336; font-size: 12px;")
        
        self.result_text.setPlainText(f"Error: {error_msg}")
        
        # Re-enable buttons
        self.process_btn.setEnabled(True)
        self.browse_btn.setEnabled(True)
        
        QMessageBox.critical(self, "処理エラー", f"エラーが発生しました:\n{error_msg}")
    
    def copy_result(self):
        """Copy result to clipboard"""
        if self.result_data:
            clipboard = QApplication.clipboard()
            formatted_json = json.dumps(self.result_data, indent=2, ensure_ascii=False)
            clipboard.setText(formatted_json)
            self.status_label.setText("📋 クリップボードにコピーしました!")
            self.status_label.setStyleSheet("color: #FF9800; font-size: 12px;")
    
    def save_result(self):
        """Save result to JSON file"""
        if not self.result_data:
            return
        
        # Generate default filename
        pdf_name = Path(self.pdf_path).stem if self.pdf_path else "result"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"{pdf_name}_extracted_{timestamp}.json"
        
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "JSON結果を保存",
            default_name,
            "JSON Files (*.json);;All Files (*)"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(self.result_data, f, indent=2, ensure_ascii=False)
                
                self.status_label.setText(f"💾 保存完了: {Path(file_path).name}")
                self.status_label.setStyleSheet("color: #9C27B0; font-size: 12px;")
                
                QMessageBox.information(
                    self, 
                    "成功", 
                    f"結果を保存しました:\n{file_path}"
                )
            except Exception as e:
                QMessageBox.critical(self, "エラー", f"ファイルを保存できませんでした:\n{str(e)}")


def main():
    """Main entry point"""
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # Set application font
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
