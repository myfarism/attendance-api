# app/services/inference.py
import numpy as np
import json
from PIL import Image
import io
import cv2
import mediapipe as mp
import tensorflow as tf
from app.config import settings


class FaceInferenceService:
    def __init__(self):
        # MediaPipe Face Detection
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detector = self.mp_face_detection.FaceDetection(
            model_selection=0,              # 1 = full range, cocok untuk selfie jarak normal
            min_detection_confidence=0.3
        )

        # Load TFLite atau fallback Keras
        try:
            self.interpreter = tf.lite.Interpreter(
                model_path=settings.TFLITE_MODEL_PATH,
                num_threads=4
            )
            self.interpreter.allocate_tensors()
            self.input_details  = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.use_tflite = True
            print(f"[Inference] TFLite aktif — {settings.TFLITE_MODEL_PATH}")
        except Exception as e:
            print(f"[Inference] TFLite gagal ({e}), fallback ke Keras")
            self.model = tf.keras.models.load_model(settings.KERAS_MODEL_PATH)
            self.use_tflite = False
            print("[Inference] Keras model aktif")

        # Load class indices
        with open(settings.CLASS_INDICES_PATH) as f:
            raw = json.load(f)
            self.idx_to_class = {v: k for k, v in raw.items()}

        print(f"[Inference] {len(self.idx_to_class)} kelas dimuat")

    def reload(self):
        """Reload model dan class indices dari disk."""
        print("[Inference] Reloading model...")

        with open(settings.CLASS_INDICES_PATH) as f:
            raw = json.load(f)
            self.idx_to_class = {v: k for k, v in raw.items()}

        try:
            self.interpreter = tf.lite.Interpreter(
                model_path=settings.TFLITE_MODEL_PATH,
                num_threads=4
            )
            self.interpreter.allocate_tensors()
            self.input_details  = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.use_tflite = True
            print(f"[Inference] TFLite reloaded — {len(self.idx_to_class)} kelas")
        except Exception as e:
            self.model = tf.keras.models.load_model(settings.KERAS_MODEL_PATH)
            self.use_tflite = False
            print(f"[Inference] Keras reloaded — {len(self.idx_to_class)} kelas")

    def detect_and_crop_face(self, image_bytes: bytes):
        pil_img = Image.open(io.BytesIO(image_bytes))

        # Fix EXIF
        try:
            from PIL.ExifTags import TAGS
            exif = pil_img._getexif()
            if exif:
                for tag, value in exif.items():
                    if TAGS.get(tag) == 'Orientation':
                        if value == 3:
                            pil_img = pil_img.rotate(180, expand=True)
                        elif value == 6:
                            pil_img = pil_img.rotate(270, expand=True)
                        elif value == 8:
                            pil_img = pil_img.rotate(90, expand=True)
                        break
        except Exception:
            pass

        # Paksa portrait: kalau lebar > tinggi, rotate 90°
        w_orig, h_orig = pil_img.size
        if w_orig > h_orig:
            pil_img = pil_img.rotate(90, expand=True)
            print(f"[Inference] Rotasi paksa 90° ({w_orig}x{h_orig} → {pil_img.size})")

        img_rgb = np.array(pil_img.convert("RGB"))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        h, w = img_bgr.shape[:2]
        print(f"[Inference] Shape final: {img_bgr.shape}")

        # Resize jika terlalu besar
        if max(h, w) > 1280:
            scale = 1280 / max(h, w)
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_bgr.shape[:2]

        cv2.imwrite("/app/debug_received.jpg", img_bgr)

        results = self.face_detector.process(img_rgb)

        if not results.detections:
            print("[Inference] MediaPipe: tidak ada wajah terdeteksi")
            return None

        best = max(results.detections, key=lambda d: d.score[0])
        bb = best.location_data.relative_bounding_box

        pad_x = bb.width  * 0.15
        pad_y = bb.height * 0.15

        x1 = max(0.0, bb.xmin - pad_x)
        y1 = max(0.0, bb.ymin - pad_y)
        x2 = min(1.0, bb.xmin + bb.width  + pad_x)
        y2 = min(1.0, bb.ymin + bb.height + pad_y)

        px1 = int(x1 * w)
        py1 = int(y1 * h)
        px2 = int(x2 * w)
        py2 = int(y2 * h)

        if px2 - px1 < 20 or py2 - py1 < 20:
            print("[Inference] Crop terlalu kecil, skip")
            return None

        face_rgb = img_rgb[py1:py2, px1:px2]
        print(f"[Inference] Wajah terdeteksi — bbox: ({px1},{py1},{px2},{py2}), "
            f"score: {best.score[0]:.3f}")

        return Image.fromarray(face_rgb)

    def preprocess(self, pil_image: Image.Image) -> np.ndarray:
        """Resize ke 224x224 dan normalisasi ke [0, 1] sesuai training."""
        img = pil_image.resize((224, 224), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    def predict(self, image_bytes: bytes) -> dict:
        # Step 1: deteksi dan crop wajah
        face_image = self.detect_and_crop_face(image_bytes)

        if face_image is None:
            return {
                "recognized": False,
                "employee_code": None,
                "confidence": 0.0,
                "message": "Wajah tidak terdeteksi — pastikan wajah menghadap kamera dengan pencahayaan cukup"
            }

        # Step 2: preprocessing
        input_data = self.preprocess(face_image)

        # Step 3: inference
        if self.use_tflite:
            self.interpreter.set_tensor(
                self.input_details[0]['index'], input_data
            )
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(
                self.output_details[0]['index']
            )[0]
        else:
            output = self.model.predict(input_data, verbose=0)[0]

        # Step 4: ambil hasil
        predicted_idx  = int(np.argmax(output))
        confidence     = float(output[predicted_idx])
        predicted_name = self.idx_to_class[predicted_idx]

        print(f"[Inference] Prediksi: {predicted_name} | "
              f"Confidence: {confidence:.4f} | "
              f"Threshold: {settings.CONFIDENCE_THRESHOLD}")

        # Step 5: cek threshold
        if confidence < settings.CONFIDENCE_THRESHOLD:
            return {
                "recognized": False,
                "employee_code": None,
                "confidence": round(confidence, 4),
                "message": f"Confidence terlalu rendah ({confidence:.1%}) — "
                           f"coba perbaiki pencahayaan atau posisi wajah"
            }

        return {
            "recognized": True,
            "employee_code": predicted_name,
            "confidence": round(confidence, 4),
            "message": "OK"
        }


inference_service = FaceInferenceService()