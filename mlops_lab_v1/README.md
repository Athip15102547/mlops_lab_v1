# Lab 06 — Model Serving API using Flask and Git (Iris Classifier)

งานนี้ประกอบด้วย 3 tasks หลัก:
1) เทรนโมเดล sklearn + บันทึก `.pkl`
2) สร้าง Flask API ให้ทำนายจาก JSON
3) อัปโหลดโปรเจคขึ้น GitHub

## โครงสร้างโฟลเดอร์
- app.py
- train_iris.py
- iris_model.pkl
- requirements.txt
- README.md

## Task 1: เทรนโมเดล + แสดง accuracy
1) python -m venv .venv
2) .venv\Scripts\activate  (Windows)  หรือ  source .venv/bin/activate (macOS/Linux)
3) pip install -r requirements.txt
4) python train_iris.py  -> ตัวอย่างผล: Test accuracy ≈ 0.9333

## Task 2: รัน API
python app.py
เปิด http://127.0.0.1:5001/

ทดสอบ POST /predict
Body (JSON): {"features": [5.1, 3.5, 1.4, 0.2]}
ผลลัพธ์ตัวอย่าง: {"input_features": [5.1, 3.5, 1.4, 0.2], "predicted_class": "setosa"}

## Task 3: Capture
- แคป terminal ที่แสดง Test accuracy
- แคป Postman ที่เรียก /predict แล้วได้ผลลัพธ์
