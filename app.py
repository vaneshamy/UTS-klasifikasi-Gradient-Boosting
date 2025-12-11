import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

df = pd.read_csv("heart.csv")

X = df.drop("target", axis=1)
y = df["target"]


# ================================
# UTILITY: CONFUSION MATRIX (GAMBAR)
# ================================
def plot_confusion_matrix(cm, title):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["Actual 0", "Actual 1"])
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.show()


# ================================
# FUNCTION UNTUK EVALUASI LENGKAP
# ================================
def full_evaluation(model, X_train, X_test, y_train, y_test, preds, title):
    # Confusion Matrix
    cm = confusion_matrix(y_test, preds)
    plot_confusion_matrix(cm, f"Confusion Matrix - {title}")

    # Probabilitas untuk ROC/AUC
    probs = model.predict_proba(X_test)[:, 1]

    # Hitung evaluasi
    acc = accuracy_score(y_test, preds)
    rec = recall_score(y_test, preds)
    pre = precision_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"===== Evaluasi {title} =====")
    print("Akurasi    :", acc)
    print("Recall     :", rec)
    print("Presisi    :", pre)
    print("F1-Score   :", f1)
    print("AUC/ROC    :", auc)

    return {
        "akurasi": acc,
        "recall": rec,
        "presisi": pre,
        "f1": f1,
        "auc": auc
    }


# ================================
# PROSES 1: MinMax → LDA → Gradient Boosting
# ================================
def proses_1(X, y):
    print("\n===== PROSES 1: MinMax → LDA → Gradient Boosting =====\n")

    # Preprocessing
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    lda = LinearDiscriminantAnalysis(n_components=1)
    X_lda = lda.fit_transform(X_scaled, y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_lda, y, test_size=0.2, random_state=42
    )

    # Training time
    start_train = time.time()
    model = GradientBoostingClassifier()
    model.fit(X_train, y_train)
    end_train = time.time()

    # Testing time
    start_test = time.time()
    preds = model.predict(X_test)
    end_test = time.time()

    # Waktu komputasi
    print("Waktu Training :", end_train - start_train, "detik")
    print("Waktu Testing  :", end_test - start_test, "detik\n")

    return full_evaluation(model, X_train, X_test, y_train, y_test, preds, "Proses 1")


# ================================
# PROSES 2: MinMax → Gradient Boosting
# ================================
def proses_2(X, y):
    print("\n===== PROSES 2: MinMax → Gradient Boosting =====\n")

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Training time
    start_train = time.time()
    model = GradientBoostingClassifier()
    model.fit(X_train, y_train)
    end_train = time.time()

    # Testing time
    start_test = time.time()
    preds = model.predict(X_test)
    end_test = time.time()

    # Waktu komputasi
    print("Waktu Training :", end_train - start_train, "detik")
    print("Waktu Testing  :", end_test - start_test, "detik\n")

    return full_evaluation(model, X_train, X_test, y_train, y_test, preds, "Proses 2")


# ================================
# JALANKAN KEDUA PROSES
# ================================
hasil_1 = proses_1(X, y)
print("\n===============================================\n")
hasil_2 = proses_2(X, y)



# ================================
# RINGKASAN PERBANDINGAN
# ================================
print("\n========== RINGKASAN PERBANDINGAN ==========\n")
print("Proses 1:", hasil_1)
print("Proses 2:", hasil_2)
