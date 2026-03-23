# ระบบแนะนำหนังด้วย Machine Learning

## ภาพรวมโปรเจค
โปรเจคนี้มีเป้าหมายเพื่อพัฒนาโมเดล Machine Learning สำหรับทำนายว่าหนังเรื่องหนึ่ง “น่าดู” หรือไม่ โดยใช้ข้อมูลต่าง ๆ เช่น ความนิยม จำนวนผู้ให้คะแนน ระยะเวลาหนัง งบประมาณ และรายได้

---

## ปัญหาที่ต้องการแก้
ในปัจจุบันมีหนังจำนวนมาก ทำให้ผู้ใช้งานตัดสินใจได้ยากว่าเรื่องไหนควรดู  
โปรเจคนี้ช่วยให้ผู้ใช้สามารถตัดสินใจได้ง่ายขึ้น โดยใช้โมเดล Machine Learning มาช่วยประเมิน

---

## ข้อมูล (Dataset)
- ใช้ไฟล์: `movies_metadata.csv`
- ข้อมูลประกอบด้วย:
  - vote_average (คะแนนเฉลี่ย)
  - vote_count (จำนวนคนโหวต)
  - runtime (ความยาวหนัง)
  - genres (ประเภทหนัง)
  - popularity (ความนิยม)
  - revenue (รายได้)
  - budget (งบประมาณ)

---

## การเตรียมข้อมูล (Data Preprocessing)
- ลบข้อมูลที่มีค่า missing
- กรองเฉพาะหนังที่มี vote_count มากกว่า 100
- แปลงข้อมูลให้เป็นตัวเลข
- ดึง genre หลักของหนัง
- ใช้ One-hot encoding สำหรับ genre

---

## การสำรวจข้อมูล (EDA)
- วิเคราะห์การกระจายของคะแนน (rating)
- วิเคราะห์จำนวน vote
- วิเคราะห์ความสัมพันธ์ระหว่าง feature (correlation)
- ตรวจสอบ class balance

---

## การพัฒนาโมเดล (Model Development)
มีการทดลองใช้หลายโมเดล ได้แก่:
- Logistic Regression
- Random Forest
- Gradient Boosting

### เทคนิคที่ใช้:
- Train/Test Split
- Cross-validation (5-fold)
- Hyperparameter Tuning (GridSearchCV)
- ใช้ F1-score เป็น metric หลัก

---

## ผลลัพธ์
เลือกโมเดลที่ดีที่สุดจากค่า F1-score เพื่อใช้งานจริง

---

## การนำไปใช้งาน (Deployment)
นำโมเดลไปสร้างเป็น Web Application ด้วย Streamlit

### ความสามารถของระบบ:
- ผู้ใช้สามารถกรอกข้อมูลหนังเอง
- แสดงผลการทำนายแบบ real-time
- แสดงค่า probability
- UI ใช้งานง่าย

---
