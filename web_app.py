from flask import Flask, render_template, request, jsonify, send_file
import os
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from pathlib import Path
import threading
import tempfile
import shutil
import subprocess
import imageio_ffmpeg
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# Create folders
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Load YOLO model
model = YOLO("yolo11n.pt")
tracker = sv.ByteTrack()
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_scale=0.5, text_padding=5)
trace_annotator = sv.TraceAnnotator(trace_length=30)

TARGET_CLASSES = [0, 1, 2, 3, 5, 7]

processing_status = {"status": "idle", "progress": 0}


def process_frame(frame: np.ndarray, frame_idx: int) -> np.ndarray:
    results = model(frame, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = detections[np.isin(detections.class_id, TARGET_CLASSES)]
    detections = tracker.update_with_detections(detections)

    labels = [
        f"#{tracker_id} {model.names[class_id]}"
        for class_id, tracker_id in zip(
            detections.class_id, detections.tracker_id
        )
    ]

    annotated_frame = frame.copy()
    annotated_frame = trace_annotator.annotate(
        scene=annotated_frame, detections=detections
    )
    annotated_frame = box_annotator.annotate(
        scene=annotated_frame, detections=detections
    )
    annotated_frame = label_annotator.annotate(
        scene=annotated_frame, detections=detections, labels=labels
    )

    return annotated_frame


def process_video(input_path, output_path):
    global processing_status
    processing_status["status"] = "processing"
    processing_status["progress"] = 0
    temp_frames_dir = None
    
    try:
        print(f"Opening input video: {input_path}")
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise Exception(f"Cannot open video: {input_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Input: {width}x{height} @ {fps}fps, {total_frames} frames")

        temp_frames_dir = tempfile.mkdtemp(prefix="tracked_frames_")
        frame_idx = 0
        print("Processing frames...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            annotated_frame = process_frame(frame, frame_idx)
            frame_path = os.path.join(temp_frames_dir, f"frame_{frame_idx:06d}.png")
            if not cv2.imwrite(frame_path, annotated_frame):
                raise Exception(f"Failed to write frame: {frame_path}")
            
            frame_idx += 1
            processing_status["progress"] = int((frame_idx / max(1, total_frames)) * 70)
            
            if frame_idx % 30 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames")
        
        cap.release()
        print(f"Total frames written: {frame_idx}")
        
        if frame_idx == 0:
            raise Exception("No frames were processed!")

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        frame_pattern = os.path.join(temp_frames_dir, "frame_%06d.png")
        ffmpeg_cmd = [
            ffmpeg_exe,
            "-y",
            "-framerate", str(fps),
            "-i", frame_pattern,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-preset", "veryfast",
            output_path,
        ]
        print(f"Encoding with FFmpeg: {' '.join(ffmpeg_cmd)}")
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise Exception(f"FFmpeg failed: {result.stderr.strip()}")
        
        # Verify output
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"✓ Video file created: {output_path}")
            print(f"  Size: {file_size} bytes ({file_size / 1024 / 1024:.2f} MB)")

            probe = cv2.VideoCapture(output_path)
            if not probe.isOpened():
                raise Exception("Output file could not be opened for verification")
            ok, _ = probe.read()
            probe.release()
            if not ok:
                raise Exception("Output file could not be decoded for verification")
        else:
            raise Exception("Output file was not created!")
        
        processing_status["status"] = "completed"
        processing_status["progress"] = 100
        print("✓ Video processing complete!")
        
    except Exception as e:
        print(f"✗ Video processing error: {str(e)}")
        import traceback
        traceback.print_exc()
        processing_status["status"] = "error"
        processing_status["error"] = str(e)
    finally:
        if temp_frames_dir and os.path.exists(temp_frames_dir):
            shutil.rmtree(temp_frames_dir, ignore_errors=True)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    global processing_status
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
            return jsonify({'error': 'Invalid file format. Supported: mp4, avi, mov, mkv, webm'}), 400
        
        # Save input file
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(input_path)
        print(f"File saved to: {input_path}")
        
        # Output path
        base_name = Path(file.filename).stem
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{base_name}_tracked.mp4')
        
        # Process in background
        processing_status["status"] = "processing"
        processing_status["progress"] = 0
        thread = threading.Thread(target=process_video, args=(input_path, output_path))
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'input_file': file.filename,
            'output_file': f'{base_name}_tracked.mp4',
            'message': 'Processing started'
        })
    except Exception as e:
        print(f"Upload error: {str(e)}")
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500


@app.route('/status')
def status():
    return jsonify(processing_status)


@app.route('/video/<filename>')
def serve_video(filename):
    try:
        # Security: prevent path traversal
        filename = secure_filename(filename)
        
        # Determine folder based on filename
        if 'tracked' in filename:
            folder = app.config['OUTPUT_FOLDER']
        else:
            folder = app.config['UPLOAD_FOLDER']
        
        file_path = os.path.join(folder, filename)
        
        print(f"[VIDEO SERVE] Requested: {filename}")
        print(f"[VIDEO SERVE] Full path: {file_path}")
        print(f"[VIDEO SERVE] Exists: {os.path.exists(file_path)}")
        
        if not os.path.exists(file_path):
            print(f"[VIDEO SERVE] ✗ File not found")
            return jsonify({'error': 'File not found'}), 404
        
        file_size = os.path.getsize(file_path)
        print(f"[VIDEO SERVE] Size: {file_size} bytes")
        
        # Support HTTP range requests for video streaming
        range_header = request.headers.get('Range', None)
        
        if range_header:
            # Parse range header
            print(f"[VIDEO SERVE] Range request: {range_header}")
            
            range_value = range_header.replace('bytes=', '').split('-')
            start = int(range_value[0]) if range_value[0] else 0
            end = int(range_value[1]) if range_value[1] else file_size - 1
            
            print(f"[VIDEO SERVE] Range: {start}-{end}/{file_size}")
            
            def generate():
                with open(file_path, 'rb') as f:
                    f.seek(start)
                    bytes_to_read = end - start + 1
                    
                    while bytes_to_read > 0:
                        chunk_size = min(8192, bytes_to_read)
                        chunk = f.read(chunk_size)
                        if not chunk:
                            break
                        yield chunk
                        bytes_to_read -= len(chunk)
            
            response = app.response_class(generate(), status=206, mimetype='video/mp4')
            response.headers.add('Content-Range', f'bytes {start}-{end}/{file_size}')
            response.headers.add('Accept-Ranges', 'bytes')
            response.headers.add('Content-Length', str(end - start + 1))
            print(f"[VIDEO SERVE] ✓ Serving with range support")
            return response
        else:
            # Regular full file response
            print(f"[VIDEO SERVE] ✓ Serving full file")
            return send_file(
                file_path,
                mimetype='video/mp4',
                as_attachment=False,
                download_name=filename
            )
            
    except Exception as e:
        print(f"[VIDEO SERVE] ✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
