#!/usr/bin/env python3
"""
Video NSFW Scanner - Detecta contenido inapropiado en videos localmente
Usa NudeNet para detección de desnudos y contenido sensible.

Requisitos:
    pip install nudenet opencv-python-headless tqdm

Uso:
    python video_nsfw_scanner.py /ruta/a/videos
    python video_nsfw_scanner.py /ruta/a/videos --output reporte.json --threshold 0.6
"""

import os
import sys
import json
import argparse
import tempfile
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Generator
from concurrent.futures import ThreadPoolExecutor
import shutil

try:
    import cv2
    from nudenet import NudeDetector
    from tqdm import tqdm
except ImportError as e:
    print(f"Error: Falta dependencia - {e}")
    print("\nInstala las dependencias con:")
    print("  pip install nudenet opencv-python-headless tqdm")
    sys.exit(1)


# Extensiones de video soportadas
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm', '.m4v', '.mpeg', '.mpg', '.3gp'}

# Categorías de NudeNet que indican contenido sensible
NSFW_CATEGORIES = {
    # Alta severidad - Desnudos explícitos
    'FEMALE_GENITALIA_EXPOSED': 0.95,
    'MALE_GENITALIA_EXPOSED': 0.95,
    'BUTTOCKS_EXPOSED': 0.80,
    'FEMALE_BREAST_EXPOSED': 0.85,
    'ANUS_EXPOSED': 0.95,
    
    # Media severidad - Contenido sugestivo
    'FEMALE_BREAST_COVERED': 0.40,
    'BUTTOCKS_COVERED': 0.30,
    'BELLY_EXPOSED': 0.20,
    
    # Baja severidad (informativo)
    'FACE_FEMALE': 0.0,
    'FACE_MALE': 0.0,
    'FEET_EXPOSED': 0.0,
    'ARMPITS_EXPOSED': 0.0,
}

# Categorías que hacen un video NO apto para YouTube
YOUTUBE_UNSAFE_CATEGORIES = {
    'FEMALE_GENITALIA_EXPOSED',
    'MALE_GENITALIA_EXPOSED', 
    'BUTTOCKS_EXPOSED',
    'FEMALE_BREAST_EXPOSED',
    'ANUS_EXPOSED',
}


@dataclass
class Detection:
    """Representa una detección de contenido NSFW"""
    category: str
    confidence: float
    frame_number: int
    timestamp_seconds: float
    bbox: tuple  # (x, y, width, height)


@dataclass
class VideoAnalysis:
    """Resultado del análisis de un video"""
    filepath: str
    filename: str
    duration_seconds: float
    frames_analyzed: int
    total_frames: int
    is_safe_for_youtube: bool
    risk_score: float  # 0-100
    detections: list
    analysis_time_seconds: float
    error: str = None


class VideoNSFWScanner:
    """Scanner de contenido NSFW en videos"""
    
    def __init__(self, confidence_threshold: float = 0.5, 
                 frame_interval: int = 30,
                 max_frames: int = 100):
        """
        Args:
            confidence_threshold: Umbral mínimo de confianza (0-1)
            frame_interval: Analizar cada N frames
            max_frames: Máximo de frames a analizar por video
        """
        self.threshold = confidence_threshold
        self.frame_interval = frame_interval
        self.max_frames = max_frames
        
        print("Cargando modelo NudeNet...")
        self.detector = NudeDetector()
        print("Modelo cargado correctamente.")
    
    def find_videos(self, directory: str) -> Generator[Path, None, None]:
        """Busca videos recursivamente en un directorio"""
        root = Path(directory)
        for ext in VIDEO_EXTENSIONS:
            yield from root.rglob(f"*{ext}")
            yield from root.rglob(f"*{ext.upper()}")
    
    def extract_frames(self, video_path: str) -> Generator[tuple, None, None]:
        """
        Extrae frames de un video para análisis
        Yields: (frame_number, timestamp, frame_image)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calcular intervalo adaptativo basado en duración
        duration = total_frames / fps if fps > 0 else 0
        if duration > 600:  # Videos > 10 min
            interval = max(self.frame_interval * 2, int(total_frames / self.max_frames))
        else:
            interval = self.frame_interval
        
        frames_yielded = 0
        frame_number = 0
        
        while frames_yielded < self.max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            timestamp = frame_number / fps if fps > 0 else 0
            yield frame_number, timestamp, frame
            
            frames_yielded += 1
            frame_number += interval
        
        cap.release()
    
    def analyze_frame(self, frame, frame_number: int, timestamp: float) -> list:
        """Analiza un frame individual"""
        detections = []
        
        # Guardar frame temporalmente (NudeNet requiere archivo)
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            cv2.imwrite(tmp.name, frame)
            try:
                results = self.detector.detect(tmp.name)
            finally:
                os.unlink(tmp.name)
        
        for det in results:
            category = det['class']
            confidence = det['score']
            
            if confidence >= self.threshold:
                bbox = det['box']  # [x1, y1, x2, y2]
                detections.append(Detection(
                    category=category,
                    confidence=round(confidence, 3),
                    frame_number=frame_number,
                    timestamp_seconds=round(timestamp, 2),
                    bbox=tuple(bbox)
                ))
        
        return detections
    
    def calculate_risk_score(self, detections: list) -> float:
        """Calcula puntuación de riesgo (0-100)"""
        if not detections:
            return 0.0
        
        max_scores = {}
        for det in detections:
            category = det.category
            severity = NSFW_CATEGORIES.get(category, 0.5)
            score = det.confidence * severity
            
            if category not in max_scores or score > max_scores[category]:
                max_scores[category] = score
        
        # Score ponderado
        total_score = sum(max_scores.values())
        risk = min(100, total_score * 100)
        
        return round(risk, 1)
    
    def is_youtube_safe(self, detections: list) -> bool:
        """Determina si el video es seguro para YouTube"""
        for det in detections:
            if det.category in YOUTUBE_UNSAFE_CATEGORIES and det.confidence >= 0.6:
                return False
        return True
    
    def analyze_video(self, video_path: str) -> VideoAnalysis:
        """Analiza un video completo"""
        start_time = datetime.now()
        path = Path(video_path)
        
        try:
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            cap.release()
            
            all_detections = []
            frames_analyzed = 0
            
            for frame_num, timestamp, frame in self.extract_frames(str(video_path)):
                detections = self.analyze_frame(frame, frame_num, timestamp)
                all_detections.extend(detections)
                frames_analyzed += 1
            
            elapsed = (datetime.now() - start_time).total_seconds()
            
            return VideoAnalysis(
                filepath=str(path.absolute()),
                filename=path.name,
                duration_seconds=round(duration, 1),
                frames_analyzed=frames_analyzed,
                total_frames=total_frames,
                is_safe_for_youtube=self.is_youtube_safe(all_detections),
                risk_score=self.calculate_risk_score(all_detections),
                detections=[asdict(d) for d in all_detections],
                analysis_time_seconds=round(elapsed, 2)
            )
            
        except Exception as e:
            elapsed = (datetime.now() - start_time).total_seconds()
            return VideoAnalysis(
                filepath=str(path.absolute()),
                filename=path.name,
                duration_seconds=0,
                frames_analyzed=0,
                total_frames=0,
                is_safe_for_youtube=False,
                risk_score=0,
                detections=[],
                analysis_time_seconds=round(elapsed, 2),
                error=str(e)
            )
    
    def scan_directory(self, directory: str, progress: bool = True) -> list:
        """Escanea un directorio completo"""
        videos = list(self.find_videos(directory))
        
        if not videos:
            print(f"No se encontraron videos en: {directory}")
            return []
        
        print(f"\nEncontrados {len(videos)} videos para analizar")
        results = []
        
        iterator = tqdm(videos, desc="Analizando") if progress else videos
        
        for video_path in iterator:
            result = self.analyze_video(str(video_path))
            results.append(result)
            
            # Mostrar alertas en tiempo real
            if not result.is_safe_for_youtube and result.error is None:
                status = "⚠️  NO APTO" 
                tqdm.write(f"{status} [{result.risk_score}%] {result.filename}")
        
        return results


def generate_report(results: list, output_path: str = None):
    """Genera reporte de resultados"""
    
    # Estadísticas
    total = len(results)
    safe = sum(1 for r in results if r.is_safe_for_youtube)
    unsafe = total - safe
    errors = sum(1 for r in results if r.error)
    
    avg_risk = sum(r.risk_score for r in results) / total if total > 0 else 0
    
    report = {
        'scan_date': datetime.now().isoformat(),
        'summary': {
            'total_videos': total,
            'safe_for_youtube': safe,
            'not_safe_for_youtube': unsafe,
            'errors': errors,
            'average_risk_score': round(avg_risk, 1)
        },
        'unsafe_videos': [
            asdict(r) for r in results 
            if not r.is_safe_for_youtube and r.error is None
        ],
        'safe_videos': [
            {'filepath': r.filepath, 'filename': r.filename, 'risk_score': r.risk_score}
            for r in results if r.is_safe_for_youtube
        ],
        'errors': [
            {'filepath': r.filepath, 'error': r.error}
            for r in results if r.error
        ]
    }
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nReporte guardado en: {output_path}")
    
    return report


def print_summary(results: list):
    """Imprime resumen en consola"""
    total = len(results)
    safe = sum(1 for r in results if r.is_safe_for_youtube)
    unsafe = [r for r in results if not r.is_safe_for_youtube and r.error is None]
    errors = [r for r in results if r.error]
    
    print("\n" + "="*60)
    print("RESUMEN DEL ANÁLISIS")
    print("="*60)
    print(f"Total de videos analizados: {total}")
    print(f"✅ Seguros para YouTube:     {safe}")
    print(f"⚠️  No aptos para YouTube:   {len(unsafe)}")
    print(f"❌ Errores:                  {len(errors)}")
    
    if unsafe:
        print("\n" + "-"*60)
        print("VIDEOS NO APTOS PARA YOUTUBE:")
        print("-"*60)
        for r in sorted(unsafe, key=lambda x: -x.risk_score):
            print(f"\n📹 {r.filename}")
            print(f"   Riesgo: {r.risk_score}%")
            print(f"   Ruta: {r.filepath}")
            
            # Mostrar detecciones principales
            categories = {}
            for d in r.detections:
                cat = d['category']
                if cat not in categories or d['confidence'] > categories[cat]:
                    categories[cat] = d['confidence']
            
            if categories:
                print("   Detecciones:")
                for cat, conf in sorted(categories.items(), key=lambda x: -x[1]):
                    if cat in YOUTUBE_UNSAFE_CATEGORIES:
                        print(f"      🔴 {cat}: {conf*100:.1f}%")
                    else:
                        print(f"      🟡 {cat}: {conf*100:.1f}%")
    
    if errors:
        print("\n" + "-"*60)
        print("ERRORES:")
        print("-"*60)
        for r in errors:
            print(f"❌ {r.filename}: {r.error}")


def main():
    parser = argparse.ArgumentParser(
        description='Escanea videos para detectar contenido NSFW',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  %(prog)s /home/user/videos
  %(prog)s /home/user/videos --output reporte.json
  %(prog)s /home/user/videos --threshold 0.7 --interval 60
        """
    )
    
    parser.add_argument('directory', help='Directorio a escanear')
    parser.add_argument('-o', '--output', help='Archivo de salida JSON')
    parser.add_argument('-t', '--threshold', type=float, default=0.5,
                        help='Umbral de confianza (0-1, default: 0.5)')
    parser.add_argument('-i', '--interval', type=int, default=30,
                        help='Intervalo de frames a analizar (default: 30)')
    parser.add_argument('-m', '--max-frames', type=int, default=100,
                        help='Máximo de frames por video (default: 100)')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Modo silencioso (sin barra de progreso)')
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.directory):
        print(f"Error: '{args.directory}' no es un directorio válido")
        sys.exit(1)
    
    scanner = VideoNSFWScanner(
        confidence_threshold=args.threshold,
        frame_interval=args.interval,
        max_frames=args.max_frames
    )
    
    results = scanner.scan_directory(args.directory, progress=not args.quiet)
    
    if results:
        print_summary(results)
        
        output_file = args.output or f"nsfw_scan_{datetime.now():%Y%m%d_%H%M%S}.json"
        generate_report(results, output_file)


if __name__ == '__main__':
    main()
