import os
import uuid
import json
import shutil
import threading
import numpy as np
from PIL import Image
from datetime import datetime

# Status training per job_id
training_jobs: dict = {}


def get_job_status(job_id: str) -> dict:
    return training_jobs.get(job_id, {"status": "not_found"})


def augment_images(source_dir: str, target_count: int = 100):
    """Augmentasi gambar di folder hingga mencapai target_count."""
    import cv2

    images = [
        f for f in os.listdir(source_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    current = len(images)
    if current >= target_count:
        return

    idx = 0
    added = 0
    while current + added < target_count:
        src_path = os.path.join(source_dir, images[idx % current])
        img = cv2.imread(src_path)
        if img is None:
            idx += 1
            continue

        aug = img.copy()
        choice = added % 6

        if choice == 0:
            aug = cv2.flip(aug, 1)
        elif choice == 1:
            M = cv2.getRotationMatrix2D(
                (img.shape[1]//2, img.shape[0]//2),
                np.random.uniform(-15, 15), 1.0
            )
            aug = cv2.warpAffine(aug, M, (img.shape[1], img.shape[0]))
        elif choice == 2:
            factor = np.random.uniform(0.7, 1.3)
            aug = np.clip(aug * factor, 0, 255).astype(np.uint8)
        elif choice == 3:
            rows, cols = img.shape[:2]
            pts1 = np.float32([[0,0],[cols,0],[0,rows]])
            pts2 = np.float32([
                [np.random.randint(0,20), np.random.randint(0,20)],
                [cols-np.random.randint(0,20), np.random.randint(0,20)],
                [np.random.randint(0,20), rows-np.random.randint(0,20)]
            ])
            M2 = cv2.getAffineTransform(pts1, pts2)
            aug = cv2.warpAffine(aug, M2, (cols, rows))
        elif choice == 4:
            zoom = np.random.uniform(0.85, 1.0)
            h, w = img.shape[:2]
            y1 = int(h * (1 - zoom) / 2)
            x1 = int(w * (1 - zoom) / 2)
            cropped = aug[y1:h-y1, x1:w-x1]
            aug = cv2.resize(cropped, (w, h))
        else:
            noise = np.random.randint(-20, 20, aug.shape, dtype=np.int16)
            aug = np.clip(aug.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        out_name = f"aug_{added:04d}.jpg"
        cv2.imwrite(os.path.join(source_dir, out_name), aug)
        added += 1
        idx += 1

    print(f"[Trainer] Augmentasi selesai: {current} → {current + added} gambar")


def run_incremental_training(
    job_id: str,
    dataset_dir: str,
    model_keras_path: str,
    model_tflite_path: str,
    class_indices_path: str,
):
    """Fine-tune model dengan kelas baru. Dijalankan di background thread."""
    import tensorflow as tf

    training_jobs[job_id] = {"status": "running", "message": "Memulai training..."}

    try:
        # Load class indices lama
        with open(class_indices_path) as f:
            class_indices = json.load(f)

        # Scan folder dataset — tiap subfolder = satu kelas
        all_classes = sorted([
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d))
        ])
        num_classes = len(all_classes)

        # Update class_indices
        new_class_indices = {name: i for i, name in enumerate(all_classes)}

        training_jobs[job_id]["message"] = f"Dataset: {num_classes} kelas ditemukan"
        print(f"[Trainer] {num_classes} kelas: {all_classes}")

        # Augmentasi semua kelas yang kurang dari 50 gambar
        for cls in all_classes:
            cls_dir = os.path.join(dataset_dir, cls)
            imgs = [
                f for f in os.listdir(cls_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            if len(imgs) < 50:
                augment_images(cls_dir, target_count=50)

        # ImageDataGenerator
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            validation_split=0.15,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
        )

        train_gen = datagen.flow_from_directory(
            dataset_dir,
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            subset='training',
            shuffle=True,
        )
        val_gen = datagen.flow_from_directory(
            dataset_dir,
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
        )

        training_jobs[job_id]["message"] = "Memuat model lama..."

        # Load model lama
        model = tf.keras.models.load_model(model_keras_path)

        # Ganti layer output sesuai jumlah kelas baru
        base_out = model.layers[-4].output  # GlobalAveragePooling2D output
        x = model.layers[-3](base_out)      # Dense 512
        x = model.layers[-2](x)             # Dropout / Dense 256
        new_output = tf.keras.layers.Dense(
            num_classes, activation='softmax', name='new_output'
        )(x)
        new_model = tf.keras.Model(inputs=model.input, outputs=new_output)

        # Freeze semua kecuali 30 layer terakhir + classifier baru
        for layer in new_model.layers[:-30]:
            layer.trainable = False

        new_model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        training_jobs[job_id]["message"] = "Training dimulai..."

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=5,
                restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5,
                patience=3, min_lr=1e-8, verbose=1
            ),
        ]

        new_model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=30,
            callbacks=callbacks,
            verbose=1,
        )

        training_jobs[job_id]["message"] = "Menyimpan model..."

        # Backup model lama
        backup_path = model_keras_path.replace('.keras', f'_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.keras')
        shutil.copy(model_keras_path, backup_path)

        # Simpan model baru
        new_model.save(model_keras_path)

        # Konversi ke TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(new_model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        with open(model_tflite_path, 'wb') as f:
            f.write(tflite_model)

        # Simpan class_indices baru
        with open(class_indices_path, 'w') as f:
            json.dump(new_class_indices, f, indent=2, ensure_ascii=False)

        training_jobs[job_id] = {
            "status": "done",
            "message": f"Training selesai. {num_classes} kelas, model disimpan.",
            "num_classes": num_classes,
            "finished_at": datetime.now().isoformat(),
        }
        print(f"[Trainer] Training selesai — {num_classes} kelas")

    except Exception as e:
        training_jobs[job_id] = {
            "status": "failed",
            "message": str(e),
        }
        print(f"[Trainer] ERROR: {e}")


def start_training_job(
    dataset_dir: str,
    model_keras_path: str,
    model_tflite_path: str,
    class_indices_path: str,
) -> str:
    job_id = str(uuid.uuid4())
    training_jobs[job_id] = {"status": "pending", "message": "Menunggu mulai..."}

    thread = threading.Thread(
        target=run_incremental_training,
        args=(job_id, dataset_dir, model_keras_path, model_tflite_path, class_indices_path),
        daemon=True,
    )
    thread.start()
    return job_id