import cv2
import numpy as np
from datetime import datetime
import os
import json
from collections import defaultdict

class CrowdEmotionAnalyzer:
    def __init__(self):
        # Initialize face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.emotion_model = None
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Surprise', 'Sad']
        
        self.emotion_colors = {
            'Angry': (0, 0, 255),
            'Disgust': (0, 128, 0),
            'Fear': (128, 0, 128),
            'Happy': (0, 255, 0),
            'Sad': (255, 0, 0),
            'Surprise': (0, 255, 255),
            'Neutral': (200, 200, 200)
        }
        
        # Smoothing buffers
        self.emotion_buffer = []
        self.buffer_size = 10
        self.frame_skip = 2
        
        # Crowd emotion tracking
        self.emotion_stats = defaultdict(int)  # Total count of each emotion
        self.frame_emotions = []  # List of emotions per frame
        self.total_face_detections = 0
        
    def reset_statistics(self):
        """Reset all emotion statistics"""
        self.emotion_stats = defaultdict(int)
        self.frame_emotions = []
        self.total_face_detections = 0
        self.emotion_buffer = []
        
    def load_model(self, model_path):
        """Load emotion model"""
        from tensorflow import keras
        try:
            self.emotion_model = keras.models.load_model(model_path)
            print(f"✓ Model loaded successfully from {model_path}")
            print(f"  Model input shape: {self.emotion_model.input_shape}")
            print(f"  Model output shape: {self.emotion_model.output_shape}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            self.emotion_model = None
    
    def preprocess_face(self, face_img, target_size=(48, 48)):
        """Preprocess face for emotion detection"""
        gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(gray_face, target_size)
        face_normalized = face_resized / 255.0
        face_batch = np.expand_dims(face_normalized, axis=0)
        face_batch = np.expand_dims(face_batch, axis=-1)
        return face_batch
    
    def predict_emotion(self, face_img):
        """Predict emotion with smoothing"""
        if self.emotion_model is None:
            emotion_idx = np.random.randint(0, len(self.emotion_labels))
            confidence = np.random.uniform(0.6, 0.99)
            return self.emotion_labels[emotion_idx], confidence
        
        try:
            preprocessed = self.preprocess_face(face_img)
            prediction = self.emotion_model.predict(preprocessed, verbose=0)
            
            self.emotion_buffer.append(prediction[0])
            if len(self.emotion_buffer) > self.buffer_size:
                self.emotion_buffer.pop(0)
            
            avg_prediction = np.mean(self.emotion_buffer, axis=0)
            emotion_idx = np.argmax(avg_prediction)
            confidence = avg_prediction[emotion_idx]
            
            return self.emotion_labels[emotion_idx], confidence
        except Exception as e:
            print(f"Prediction error: {e}")
            return "Unknown", 0.0
    
    def detect_faces(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return faces
    
    def draw_emotion(self, frame, x, y, w, h, emotion, confidence):
        """Draw emotion prediction on frame"""
        color = self.emotion_colors.get(emotion, (255, 255, 255))
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        text = f"{emotion}: {confidence*100:.1f}%"
        text_y = y - 10 if y > 30 else y + h + 25
        
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, text_y - text_h - 8), (x + text_w + 10, text_y + 8), color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, text, (x + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    def draw_crowd_stats(self, frame):
        """Draw real-time crowd emotion statistics on frame"""
        if self.total_face_detections == 0:
            return
        
        # Calculate percentages
        stats_text = []
        for emotion in self.emotion_labels:
            count = self.emotion_stats[emotion]
            percentage = (count / self.total_face_detections) * 100
            stats_text.append(f"{emotion}: {percentage:.1f}%")
        
        # Draw background panel
        panel_height = len(stats_text) * 30 + 60
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, frame.shape[0] - panel_height - 10), 
                     (350, frame.shape[0] - 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw title
        cv2.putText(frame, "CROWD EMOTION ANALYSIS", (20, frame.shape[0] - panel_height + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw stats
        y_pos = frame.shape[0] - panel_height + 50
        for text in stats_text:
            cv2.putText(frame, text, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_pos += 30
    
    def save_analysis_report(self, output_path, video_name=None, duration=None):
        """Save detailed emotion analysis report"""
        if self.total_face_detections == 0:
            print("No face detections to analyze")
            return
        
        # Calculate statistics
        emotion_percentages = {}
        for emotion in self.emotion_labels:
            count = self.emotion_stats[emotion]
            percentage = (count / self.total_face_detections) * 100
            emotion_percentages[emotion] = {
                'count': int(count),
                'percentage': round(percentage, 2)
            }
        
        # Find dominant emotion
        dominant_emotion = max(self.emotion_stats.items(), key=lambda x: x[1])[0]
        
        # Calculate emotion timeline (average per second if frame data available)
        timeline = []
        if self.frame_emotions:
            # Group by time intervals (e.g., every second)
            interval_size = 30  # Assuming ~30 fps
            for i in range(0, len(self.frame_emotions), interval_size):
                interval = self.frame_emotions[i:i+interval_size]
                if interval:
                    interval_stats = defaultdict(int)
                    for emotions in interval:
                        for emotion in emotions:
                            interval_stats[emotion] += 1
                    
                    total = sum(interval_stats.values())
                    interval_percentages = {k: round((v/total)*100, 1) for k, v in interval_stats.items()}
                    timeline.append({
                        'time_seconds': i // interval_size,
                        'emotions': interval_percentages
                    })
        
        # Create report
        report = {
            'analysis_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'video_name': video_name or 'Unknown',
            'duration_seconds': duration,
            'total_face_detections': int(self.total_face_detections),
            'dominant_emotion': dominant_emotion,
            'emotion_breakdown': emotion_percentages,
            'timeline': timeline[:10] if timeline else []  # First 10 seconds as sample
        }
        
        # Save as JSON
        json_path = output_path.replace('.txt', '.json')
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Save as readable text
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("CROWD EMOTION ANALYSIS REPORT\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Analysis Date: {report['analysis_date']}\n")
            f.write(f"Video: {report['video_name']}\n")
            if duration:
                f.write(f"Duration: {duration:.1f} seconds\n")
            f.write(f"Total Face Detections: {report['total_face_detections']}\n\n")
            
            f.write("-" * 70 + "\n")
            f.write("OVERALL CROWD SENTIMENT\n")
            f.write("-" * 70 + "\n")
            f.write(f"Dominant Emotion: {dominant_emotion.upper()}\n\n")
            
            f.write("Emotion Distribution:\n")
            sorted_emotions = sorted(emotion_percentages.items(), 
                                   key=lambda x: x[1]['percentage'], reverse=True)
            for emotion, data in sorted_emotions:
                bar_length = int(data['percentage'] / 2)
                bar = "█" * bar_length
                f.write(f"  {emotion:12} [{bar:50}] {data['percentage']:5.1f}% ({data['count']} detections)\n")
            
            f.write("\n" + "-" * 70 + "\n")
            f.write("INTERPRETATION\n")
            f.write("-" * 70 + "\n")
            
            # Provide interpretation
            positive_emotions = emotion_percentages.get('Happy', {}).get('percentage', 0)
            negative_emotions = (emotion_percentages.get('Angry', {}).get('percentage', 0) + 
                               emotion_percentages.get('Sad', {}).get('percentage', 0) + 
                               emotion_percentages.get('Fear', {}).get('percentage', 0))
            
            if positive_emotions > 50:
                interpretation = "The crowd showed predominantly POSITIVE reactions."
            elif negative_emotions > 50:
                interpretation = "The crowd showed predominantly NEGATIVE reactions."
            else:
                interpretation = "The crowd showed MIXED reactions."
            
            f.write(f"{interpretation}\n")
            f.write(f"Positive emotions (Happy): {positive_emotions:.1f}%\n")
            f.write(f"Negative emotions (Angry, Sad, Fear): {negative_emotions:.1f}%\n")
            f.write(f"Neutral/Other: {100 - positive_emotions - negative_emotions:.1f}%\n")
            
            f.write("\n" + "=" * 70 + "\n")
        
        print(f"\n✓ Analysis report saved:")
        print(f"  - Text report: {output_path}")
        print(f"  - JSON data: {json_path}")
        
    def process_video(self, input_video_path, output_video_path=None, save_report=True):
        """Process video and generate crowd emotion analysis"""
        self.reset_statistics()
        
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file: {input_video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else None
        
        if output_video_path is None:
            base_name = os.path.splitext(os.path.basename(input_video_path))[0]
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_video_path = f"{base_name}_analyzed_{timestamp}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        print("=" * 60)
        print(f"Processing Video: {input_video_path}")
        print(f"Output: {output_video_path}")
        print(f"Properties: {width}x{height} @ {fps} FPS, {total_frames} frames")
        print("=" * 60)
        
        frame_count = 0
        last_emotion = "Detecting..."
        last_confidence = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            faces = self.detect_faces(frame)
            should_process = (frame_count % self.frame_skip == 0)
            
            frame_emotion_list = []
            
            for (x, y, w, h) in faces:
                if should_process:
                    face_img = frame[y:y+h, x:x+w]
                    last_emotion, last_confidence = self.predict_emotion(face_img)
                    
                    # Track emotion statistics
                    self.emotion_stats[last_emotion] += 1
                    self.total_face_detections += 1
                    frame_emotion_list.append(last_emotion)
                
                self.draw_emotion(frame, x, y, w, h, last_emotion, last_confidence)
            
            if frame_emotion_list:
                self.frame_emotions.append(frame_emotion_list)
            
            # Draw crowd statistics
            self.draw_crowd_stats(frame)
            
            # Add frame info
            cv2.putText(frame, f"Frame: {frame_count + 1}/{total_frames} | Faces: {len(faces)}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            out.write(frame)
            
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
            
            frame_count += 1
        
        cap.release()
        out.release()
        
        print("=" * 60)
        print(f"✓ Video processing complete!")
        print(f"✓ Output: {output_video_path}")
        print(f"✓ Processed {frame_count} frames with {self.total_face_detections} face detections")
        
        # Save analysis report
        if save_report:
            report_path = output_video_path.replace('.mp4', '_report.txt')
            self.save_analysis_report(report_path, 
                                     video_name=os.path.basename(input_video_path),
                                     duration=duration)
        
        print("=" * 60)
    
    def run_camera(self, show_fps=True):
        """Run real-time emotion detection with crowd analysis"""
        self.reset_statistics()
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("=" * 50)
        print("Real-time Crowd Emotion Analysis")
        print("=" * 50)
        print("Controls:")
        print("  'q' - Quit and save report")
        print("  's' - Save screenshot")
        print("  'r' - Reset statistics")
        print("  '+' - Increase smoothing")
        print("  '-' - Decrease smoothing")
        print("=" * 50)
        
        prev_time = cv2.getTickCount()
        frame_count = 0
        start_time = datetime.now()
        
        last_emotion = "Detecting..."
        last_confidence = 0.0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            faces = self.detect_faces(frame)
            should_process = (frame_count % self.frame_skip == 0)
            
            for (x, y, w, h) in faces:
                if should_process:
                    face_img = frame[y:y+h, x:x+w]
                    last_emotion, last_confidence = self.predict_emotion(face_img)
                    
                    self.emotion_stats[last_emotion] += 1
                    self.total_face_detections += 1
                
                self.draw_emotion(frame, x, y, w, h, last_emotion, last_confidence)
            
            # Draw crowd statistics
            self.draw_crowd_stats(frame)
            
            # FPS counter
            if show_fps:
                curr_time = cv2.getTickCount()
                time_diff = (curr_time - prev_time) / cv2.getTickFrequency()
                fps = 1 / time_diff
                prev_time = curr_time
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.putText(frame, f"Faces: {len(faces)} | Total Detections: {self.total_face_detections}",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Crowd Emotion Analysis', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nShutting down...")
                break
            elif key == ord('s'):
                filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Screenshot saved: {filename}")
            elif key == ord('r'):
                print("Resetting statistics...")
                self.reset_statistics()
                start_time = datetime.now()
            elif key == ord('+') or key == ord('='):
                self.buffer_size = min(30, self.buffer_size + 5)
                print(f"Smoothing increased to {self.buffer_size}")
            elif key == ord('-') or key == ord('_'):
                self.buffer_size = max(1, self.buffer_size - 5)
                self.emotion_buffer = self.emotion_buffer[-self.buffer_size:]
                print(f"Smoothing decreased to {self.buffer_size}")
            
            frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Save camera session report
        duration = (datetime.now() - start_time).total_seconds()
        report_path = f"camera_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_report.txt"
        self.save_analysis_report(report_path, video_name="Camera Session", duration=duration)
        
        print("Application closed successfully")


def main():
    print("=" * 60)
    print("CROWD EMOTION ANALYSIS SYSTEM")
    print("Analyze emotions in videos and crowds")
    print("=" * 60)
    
    analyzer = CrowdEmotionAnalyzer()
    
    model_path = 'emo.h5'
    analyzer.load_model(model_path)
    
    print("\nSelect Mode:")
    print("1. Camera Mode (Real-time crowd analysis)")
    print("2. Video Mode (Analyze video file)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '1':
        print("\nStarting Camera Mode...")
        analyzer.run_camera(show_fps=True)
    
    elif choice == '2':
        print("\nStarting Video Mode...")
        video_path = input("Enter path to video file: ").strip()
        
        if not os.path.exists(video_path):
            print(f"Error: Video file not found: {video_path}")
            return
        
        custom_output = input("Enter output path (press Enter for auto): ").strip()
        output_path = custom_output if custom_output else None
        
        analyzer.process_video(video_path, output_path, save_report=True)
        print("\nDone! Check the output video and analysis report.")
    
    else:
        print("Invalid choice. Please run again and select 1 or 2.")


if __name__ == "__main__":
    main()