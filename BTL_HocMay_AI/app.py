import cv2
import numpy as np
from tkinter import *
from PIL import Image, ImageTk, ImageFont, ImageDraw
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ================= LOAD MODEL =================
print("[INFO] Đang tải model...")
yolo = YOLO("yolov8n.pt")
mask_model = load_model("mask_detector.h5")

# load font tiếng Việt
font = ImageFont.truetype("arial.ttf", 20)

# ================= CAMERA =================
cap = cv2.VideoCapture(0)

# ================= TKINTER =================
root = Tk()
root.title("HỆ THỐNG NHẬN DIỆN KHẨU TRANG")
root.geometry("1000x700")
root.configure(bg="#f1f5f9")

# ================= HEADER =================
Label(root,
      text="😷 HỆ THỐNG NHẬN DIỆN KHẨU TRANG",
      font=("Arial", 20, "bold"),
      bg="#f1f5f9", fg="#137ce4").pack(pady=10)

main_frame = Frame(root, bg="#f1f5f9")
main_frame.pack()

camera_label = Label(main_frame)
camera_label.grid(row=0, column=0, padx=10)

info_frame = Frame(main_frame, bg="white", bd=1, relief="solid")
info_frame.grid(row=0, column=1, padx=10, sticky="n")

# ================= STATUS =================
Label(info_frame, text="📊 Thống kê",
      font=("Arial", 14, "bold"),
      bg="white").pack(pady=5)

status_label = Label(info_frame,
                     text="Đang chạy...",
                     font=("Arial", 12),
                     bg="white", justify=LEFT)
status_label.pack(padx=10, pady=5)

# ================= NOTE =================
Label(info_frame,
      text="⚠️ Lưu ý:\n- Đủ ánh sáng\n- Đeo khẩu trang che kín mũi & miệng\n- Không đứng quá xa/gần",
      font=("Arial", 10),
      bg="#fff7ed",
      justify=LEFT,
      padx=8, pady=8).pack(pady=10, fill="x")

# ================= UPDATE =================
def update_frame():
    ret, frame = cap.read()
    if not ret:
        return

    mask_count = 0
    no_mask_count = 0

    results = yolo(frame)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # ====== THU NHỎ KHUNG ======
        w = x2 - x1
        h = y2 - y1
        scale = 0.75

        x1 = int(x1 + w * (1 - scale) / 2)
        y1 = int(y1 + h * (1 - scale) / 2)
        x2 = int(x2 - w * (1 - scale) / 2)
        y2 = int(y2 - h * (1 - scale) / 2)

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue

        face = cv2.resize(face, (224, 224))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = img_to_array(face)
        face = preprocess_input(face)
        face = np.expand_dims(face, axis=0)

        mask, no_mask = mask_model.predict(face, verbose=0)[0]

        if mask > no_mask:
            label = "Đeo khẩu trang"
            color = (0, 200, 0)
            mask_count += 1
        else:
            label = "Không đeo"
            color = (255, 0, 0)
            no_mask_count += 1

        conf = max(mask, no_mask) * 100

        # ====== VẼ KHUNG ======
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ====== VẼ TEXT BẰNG PIL (KHÔNG LỖI FONT) ======
        img_pil = Image.fromarray(frame)
        draw = ImageDraw.Draw(img_pil)

        text = f"{label} {conf:.1f}%"

        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2], bbox[3]

        # nền chữ
        draw.rectangle([x1, y1 - th - 10, x1 + tw + 10, y1],
                       fill=(0, 0, 0))

        # chữ
        draw.text((x1 + 5, y1 - th - 5),
                  text,
                  font=font,
                  fill=color)

        frame = np.array(img_pil)

    total = mask_count + no_mask_count

    status_label.config(
        text=f"✅ Đeo khẩu trang: {mask_count}\n"
             f"❌ Không đeo: {no_mask_count}\n"
             f"👥 Tổng: {total}"
    )

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame)
    imgtk = ImageTk.PhotoImage(image=img)

    camera_label.imgtk = imgtk
    camera_label.configure(image=imgtk)

    root.after(10, update_frame)

# ================= RUN =================
update_frame()
root.mainloop()

cap.release()
cv2.destroyAllWindows()