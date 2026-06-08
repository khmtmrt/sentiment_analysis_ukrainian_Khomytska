from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import numpy as np
import os

class SentimentClassifier:
    def __init__(self, model_path="sentiment_model.pkl", use_svm=False):
        """
        Ініціалізує класифікатор.
        :param use_svm: Якщо True, використовується метод опорних векторів (SVM).
                        Інакше - Логістична Регресія (швидша).
        """
        self.model_path = model_path
        if use_svm:
            self.model = SVC(kernel='linear', probability=True, random_state=42, class_weight='balanced')
        else:
            self.model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')

    def train(self, X: np.ndarray, y: np.ndarray):
        """
        Тренує класифікатор на векторах.
        """
        print("Поділ даних на тренувальну та тестову вибірки...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"Тренування класифікатора ({self.model.__class__.__name__})...")
        self.model.fit(X_train, y_train)
        
        print("Оцінка моделі на тестовій вибірці...")
        y_pred = self.model.predict(X_test)
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("Classification Report:\n", classification_report(y_test, y_pred))

    def save_model(self):
        """Зберігає модель на диск."""
        joblib.dump(self.model, self.model_path)
        print(f"Модель класифікації збережено у {self.model_path}")

    def load_model(self):
        """Завантажує модель з диску."""
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            print("Модель класифікації завантажено.")
        else:
            raise FileNotFoundError(f"Файл {self.model_path} не знайдено.")

    def predict(self, vector: np.ndarray) -> dict:
        """
        Передбачає тональність вектора.
        Повертає словник з класом та ймовірністю (confidence score).
        """
        vector_2d = vector.reshape(1, -1)
        prediction = self.model.predict(vector_2d)[0]
        
        # Отримуємо ймовірності, якщо модель підтримує predict_proba
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(vector_2d)[0]
            confidence = max(probabilities)
        else:
            confidence = 1.0 # Якщо SVM без probability=True
            
        return {
            "label": int(prediction),
            "confidence": float(confidence)
        }
