from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from nlp_processor import NLPProcessor
from vectorizer import ReviewVectorizer
from classifier import SentimentClassifier

app = FastAPI(title="Ukrainian Sentiment Analysis API",
              description="API для розпізнавання емоційної тональності україномовних текстів")

# Глобальні змінні для моделей
nlp_processor = None
vectorizer = None
classifier = None

class ReviewRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    original_text: str
    sentiment_class: str
    confidence: float
    is_sarcastic: bool = False
    sarcasm_score: float = 0.0

@app.on_event("startup")
def load_models():
    """
    Завантажує моделі в пам'ять при старті сервера.
    """
    global nlp_processor, vectorizer, classifier
    print("Ініціалізація NLP процесора...")
    nlp_processor = NLPProcessor()
    
    print("Завантаження Word2Vec моделі...")
    vectorizer = ReviewVectorizer()
    try:
        vectorizer.load_model()
    except FileNotFoundError:
        print("УВАГА: Модель Word2Vec не знайдена. Спочатку запустіть train_pipeline.py")
        
    print("Завантаження моделі класифікації...")
    classifier = SentimentClassifier()
    try:
        classifier.load_model()
    except FileNotFoundError:
        print("УВАГА: Модель класифікації не знайдена. Спочатку запустіть train_pipeline.py")

@app.post("/analyze", response_model=SentimentResponse)
def analyze_sentiment(request: ReviewRequest):
    """
    Ендпоінт для аналізу тональності тексту.
    """
    text = request.text.strip()
    
    # Перевірка на пустий запит
    if not text:
        raise HTTPException(status_code=400, detail="Текст для аналізу не може бути порожнім.")
        
    # Крок 1: Лематизація та очищення
    lemmas = nlp_processor.lemmatize(text)
    
    # Якщо після очищення немає слів
    if not lemmas:
        raise HTTPException(status_code=400, detail="Текст не містить значущих слів для аналізу (можливо, лише пунктуація або стоп-слова).")
        
    # Крок 2: Векторизація
    try:
        vector = vectorizer.get_features(text, lemmas)
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    # Крок 3: Класифікація
    try:
        prediction = classifier.predict(vector)
    except Exception as e:
        raise HTTPException(status_code=500, detail="Помилка класифікації (можливо, модель не завантажена).")
    
    # Інтерпретація результату (1 - позитивний, 0 - негативний/нейтральний)
    sarcasm_score, sarcasm_type = nlp_processor.detect_sarcasm(text)
    is_sarcastic = sarcasm_score >= 0.5
    
    if is_sarcastic:
        if sarcasm_type == "positive":
            sentiment_label = "Сарказм (Позитивний)"
        else:
            sentiment_label = "Сарказм (Негативний)"
        # Знижуємо впевненість оригінальної моделі, бо вона могла помилитись
        prediction["confidence"] = max(0.5, prediction["confidence"] - 0.2)
    else:
        sentiment_label = "Позитивний" if prediction["label"] == 1 else "Негативний"
    
    return SentimentResponse(
        original_text=request.text,
        sentiment_class=sentiment_label,
        confidence=prediction["confidence"],
        is_sarcastic=is_sarcastic,
        sarcasm_score=sarcasm_score
    )
