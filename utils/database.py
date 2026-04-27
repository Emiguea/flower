import os
import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional, Any
from contextlib import contextmanager
from config import config


class RecognitionDatabase:
    def __init__(self, db_path: str = config.DATABASE_PATH):
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS recognition_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT NOT NULL,
                    recognized_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    top1_class_idx INTEGER,
                    top1_class_name TEXT,
                    top1_confidence REAL,
                    top2_class_idx INTEGER,
                    top2_class_name TEXT,
                    top2_confidence REAL,
                    top3_class_idx INTEGER,
                    top3_class_name TEXT,
                    top3_confidence REAL,
                    all_results TEXT,
                    inference_time_ms REAL
                )
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_recognized_at 
                ON recognition_history(recognized_at)
            ''')
            
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_top1_class_name 
                ON recognition_history(top1_class_name)
            ''')
            
            conn.commit()
    
    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def add_recognition(
        self,
        image_path: str,
        top_results: List[Dict],
        inference_time_ms: Optional[float] = None
    ) -> int:
        if len(top_results) < 1:
            raise ValueError("At least one top result is required")
        
        all_results_json = json.dumps(top_results, ensure_ascii=False)
        
        top1 = top_results[0] if len(top_results) > 0 else {}
        top2 = top_results[1] if len(top_results) > 1 else {}
        top3 = top_results[2] if len(top_results) > 2 else {}
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO recognition_history (
                    image_path, recognized_at,
                    top1_class_idx, top1_class_name, top1_confidence,
                    top2_class_idx, top2_class_name, top2_confidence,
                    top3_class_idx, top3_class_name, top3_confidence,
                    all_results, inference_time_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                image_path, datetime.now().isoformat(),
                top1.get('class_idx'), top1.get('class_name'), top1.get('confidence'),
                top2.get('class_idx'), top2.get('class_name'), top2.get('confidence'),
                top3.get('class_idx'), top3.get('class_name'), top3.get('confidence'),
                all_results_json, inference_time_ms
            ))
            conn.commit()
            return cursor.lastrowid
    
    def get_history(
        self,
        limit: int = 100,
        offset: int = 0,
        class_name: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        min_confidence: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        query = '''
            SELECT * FROM recognition_history WHERE 1=1
        '''
        params = []
        
        if class_name:
            query += ' AND top1_class_name LIKE ?'
            params.append(f'%{class_name}%')
        
        if start_date:
            query += ' AND recognized_at >= ?'
            params.append(start_date.isoformat())
        
        if end_date:
            query += ' AND recognized_at <= ?'
            params.append(end_date.isoformat())
        
        if min_confidence is not None:
            query += ' AND top1_confidence >= ?'
            params.append(min_confidence)
        
        query += ' ORDER BY recognized_at DESC LIMIT ? OFFSET ?'
        params.extend([limit, offset])
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
        
        results = []
        for row in rows:
            result = dict(row)
            result['all_results'] = json.loads(result['all_results']) if result['all_results'] else []
            results.append(result)
        
        return results
    
    def get_history_count(
        self,
        class_name: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        min_confidence: Optional[float] = None
    ) -> int:
        query = 'SELECT COUNT(*) FROM recognition_history WHERE 1=1'
        params = []
        
        if class_name:
            query += ' AND top1_class_name LIKE ?'
            params.append(f'%{class_name}%')
        
        if start_date:
            query += ' AND recognized_at >= ?'
            params.append(start_date.isoformat())
        
        if end_date:
            query += ' AND recognized_at <= ?'
            params.append(end_date.isoformat())
        
        if min_confidence is not None:
            query += ' AND top1_confidence >= ?'
            params.append(min_confidence)
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return cursor.fetchone()[0]
    
    def get_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM recognition_history WHERE id = ?', (record_id,))
            row = cursor.fetchone()
        
        if row:
            result = dict(row)
            result['all_results'] = json.loads(result['all_results']) if result['all_results'] else []
            return result
        return None
    
    def delete_record(self, record_id: int) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM recognition_history WHERE id = ?', (record_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    def delete_all(self) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM recognition_history')
            conn.commit()
            return cursor.rowcount
    
    def get_statistics(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('SELECT COUNT(*) FROM recognition_history')
            total_count = cursor.fetchone()[0]
            
            cursor.execute('''
                SELECT top1_class_name, COUNT(*) as cnt
                FROM recognition_history
                GROUP BY top1_class_name
                ORDER BY cnt DESC
                LIMIT 10
            ''')
            top_classes = cursor.fetchall()
            
            cursor.execute('''
                SELECT AVG(top1_confidence) FROM recognition_history
            ''')
            avg_confidence = cursor.fetchone()[0] or 0.0
            
            cursor.execute('''
                SELECT MIN(recognized_at), MAX(recognized_at)
                FROM recognition_history
            ''')
            date_range = cursor.fetchone()
        
        return {
            'total_recognitions': total_count,
            'top_classes': [{'class_name': row[0], 'count': row[1]} for row in top_classes],
            'average_confidence': round(avg_confidence, 4),
            'first_recognition': date_range[0],
            'last_recognition': date_range[1]
        }
    
    def get_unique_classes(self) -> List[str]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT DISTINCT top1_class_name 
                FROM recognition_history 
                WHERE top1_class_name IS NOT NULL
                ORDER BY top1_class_name
            ''')
            return [row[0] for row in cursor.fetchall()]
