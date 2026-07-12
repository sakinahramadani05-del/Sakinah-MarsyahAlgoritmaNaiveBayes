import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

data = []
label = []

folder_sehat = "Daun Sehat"
folder_sakit = "Daun Sakit"

for file in os.listdir(folder_sehat):
    path = os.path.join(folder_sehat, file)
    img = cv2.imread(path)
    if img is not None:
        img = cv2.resize(img, (64, 64))
        img = img.flatten()
        data.append(img)
        label.append(0)

for file in os.listdir(folder_sakit):
    path = os.path.join(folder_sakit, file)
    img = cv2.imread(path)
    if img is not None:
        img = cv2.resize(img, (64, 64))
        img = img.flatten()
        data.append(img)
        label.append(1)

data = np.array(data)
label = np.array(label)

X_train, X_test, y_train, y_test = train_test_split(
    data, label, test_size=0.2, random_state=42
)

model = GaussianNB()
model.fit(X_train, y_train)

prediksi = model.predict(X_test)
akurasi = accuracy_score(y_test, prediksi)

print("Jumlah Data :", len(data))
print("Data Latih  :", len(X_train))
print("Data Uji    :", len(X_test))
print("Akurasi     :", round(akurasi * 100, 2), "%")

cm = confusion_matrix(y_test, prediksi)

print("\nConfusion Matrix:")
print(cm)

print("\nLaporan Klasifikasi:")
print(classification_report(y_test, prediksi,
      target_names=["Daun Sehat", "Daun Sakit"]))

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.title("Confusion Matrix Naive Bayes")
plt.ylabel("Label Asli")
plt.xlabel("Label Prediksi")
plt.xticks([0, 1], ["Sehat", "Sakit"])
plt.yticks([0, 1], ["Sehat", "Sakit"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i][j]),
                 ha='center', va='center',
                 color='white' if cm[i][j] > 20 else 'black',
                 fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()
print("Grafik disimpan: confusion_matrix.png")

nama_gambar = input("\nMasukkan nama gambar yang ingin diuji: ")
img = cv2.imread(nama_gambar)

if img is None:
    print("Gambar tidak ditemukan!")
else:
    img = cv2.resize(img, (64, 64))
    img = img.flatten().reshape(1, -1)
    hasil = model.predict(img)
    if hasil[0] == 0:
        print("Hasil Prediksi : Daun Sehat")
    else:
        print("Hasil Prediksi : Daun Sakit")
