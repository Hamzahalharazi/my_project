import os
import numpy as np
import librosa
import sounddevice as sd
import soundfile as sf
import joblib
from gtts import gTTS
import playsound
from tkinter import *
from tkinter import messagebox, simpledialog
from sklearn.neighbors import KNeighborsClassifier

# إعدادات
DATA_DIR = "data"
SAMPLE_RATE = 16000
DURATION = 3
N_MFCC = 13
MODEL_FILE = "model.pkl"

# -------- الصوت --------
def speak(text):
    try:
        tts = gTTS(text=text, lang='ar')
        filename = "temp.mp3"
        tts.save(filename)
        playsound.playsound(filename)
        os.remove(filename)
    except:
        print("❌ فشل في نطق النص.")

# -------- التسجيل --------
def record_voice(filename, duration=DURATION):
    print("🎙️ جاري التسجيل...")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    sf.write(filename, audio, SAMPLE_RATE)
    print("✅ تم حفظ التسجيل:", filename)

# -------- المعالجة --------
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    return np.mean(mfcc.T, axis=0)

def get_people():
    return [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]

# -------- تدريب --------
def train_model():
    X, y = [], []
    labels = {}
    label_id = 0

    for person in get_people():
        person_path = os.path.join(DATA_DIR, person)
        for file in os.listdir(person_path):
            if file.endswith(".wav"):
                try:
                    path = os.path.join(person_path, file)
                    features = extract_features(path)
                    X.append(features)
                    y.append(label_id)
                except Exception as e:
                    print("❌ خطأ في الملف:", path, e)
        if X:
            labels[label_id] = person
            label_id += 1

    if len(X) < 1:
        messagebox.showerror("خطأ", "❌ لا توجد بيانات صوتية كافية لتدريب النموذج.")
        return None

    k = min(3, len(X))
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X, y)
    joblib.dump((model, labels), MODEL_FILE)
    messagebox.showinfo("نجاح", "✅ تم تدريب النموذج بنجاح.")
    return model, labels

# -------- التعرف --------
def recognize_voice():
    if not os.path.exists(MODEL_FILE):
        messagebox.showwarning("🚫 تنبيه", "يرجى تدريب النموذج أولاً.")
        return

    model, labels = joblib.load(MODEL_FILE)
    tmp_file = "temp.wav"
    record_voice(tmp_file)

    try:
        features = extract_features(tmp_file).reshape(1, -1)
        pred = model.predict(features)[0]
        name = labels.get(pred, "غير معروف")
        result_label.config(text=f"✅ الصوت يخص: {name}", fg="green", font=("Tajawal", 18, "bold"))
        speak(f"هذا صوت {name}")
    except Exception as e:
        messagebox.showerror("خطأ", f"❌ حدث خطأ أثناء التعرّف: {e}")

# -------- تسجيل متعدد --------
def record_for_person():
    name = simpledialog.askstring("تسجيل", "📝 أدخل اسم الشخص:")
    if not name:
        return

    try:
        num = simpledialog.askinteger("عدد التسجيلات", "كم عدد التسجيلات التي تريد؟", minvalue=1, maxvalue=10)
        if not num:
            return
    except:
        num = 3

    person_dir = os.path.join(DATA_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    existing = len([f for f in os.listdir(person_dir) if f.endswith(".wav")])

    for i in range(num):
        messagebox.showinfo("تسجيل", f"🎙️ التسجيل رقم {i+1} من {num} - تكلم الآن...")
        filename = os.path.join(person_dir, f"{existing + i + 1}.wav")
        record_voice(filename)
        messagebox.showinfo("✅", f"تم حفظ التسجيل رقم {i+1} في:\n{filename}")

# -------- التعليمات --------
def show_info():
    info = (
        "📚 تعليمات الاستخدام:\n\n"
        "1. اضغط '➕ تسجيل صوت لشخص' وأدخل الاسم.\n"
        "2. سجل عدة ملفات صوتية لكل شخص.\n"
        "3. اضغط '🔁 تدريب النموذج'.\n"
        "4. اضغط '🎤 تعرف على المتحدث' لتجربة التعرّف."
    )
    messagebox.showinfo("التعليمات", info)

# -------- الواجهة --------
root = Tk()
root.title("🔊 نظام التعرف على المتحدث")
root.geometry("700x600")
root.configure(bg="#2c3e50")

title = Label(root, text="🔊 نظام التعرف على الصوت", font=("Tajawal", 28, "bold"), bg="#2c3e50", fg="white")
title.pack(pady=30)

Button(root, text="➕ تسجيل صوت لشخص", width=40, height=2, bg="#27ae60", fg="white", font=("Tajawal", 16),
       command=record_for_person).pack(pady=15)

Button(root, text="🔁 تدريب النموذج", width=40, height=2, bg="#2980b9", fg="white", font=("Tajawal", 16),
       command=train_model).pack(pady=15)

Button(root, text="🎤 تعرف على المتحدث", width=40, height=2, bg="#e67e22", fg="white", font=("Tajawal", 16),
       command=recognize_voice).pack(pady=15)

Button(root, text="ℹ️ تعليمات", width=40, height=2, bg="#8e44ad", fg="white", font=("Tajawal", 16),
       command=show_info).pack(pady=15)

result_label = Label(root, text="", font=("Tajawal", 20), bg="#2c3e50", fg="white")
result_label.pack(pady=30)

Button(root, text="🚪 خروج", width=20, height=2, command=root.quit, bg="#c0392b", fg="white", font=("Tajawal", 14)).pack(pady=20)

root.mainloop()
