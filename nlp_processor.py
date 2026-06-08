import spacy
import re

class NLPProcessor:
    def __init__(self, model_name="uk_core_news_sm"):
        """
        Ініціалізує spaCy з україномовною моделлю.
        """
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            raise OSError(f"Модель {model_name} не знайдена. Спочатку виконайте: python -m spacy download {model_name}")

    def clean_text(self, text: str) -> str:
        """
        Очищає текст від пунктуації, спецсимволів та переводить у нижній регістр.
        """
        if not isinstance(text, str):
            return ""
            
        # Переведення в нижній регістр
        text = text.lower()
        # Видалення пунктуації та чисел (залишаємо тільки букви та пробіли, адаптовано для укр. мови)
        text = re.sub(r'[^а-яіїєґa-z\s]', ' ', text)
        # Видалення зайвих пробілів
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def lemmatize(self, text: str) -> list:
        """
        Лематизація тексту та видалення стоп-слів.
        Повертає список лем.
        """
        cleaned_text = self.clean_text(text)
        if not cleaned_text:
            return []
            
        doc = self.nlp(cleaned_text)
        lemmas = [token.lemma_ for token in doc if not token.is_stop and not token.is_space]
        return lemmas

    def detect_sarcasm(self, text: str) -> tuple[float, str]:
        """
        Евристичний метод для виявлення ознак сарказму у тексті.
        Повертає кортеж: (значення від 0.0 до 1.0, тип сарказму "negative" або "positive").
        """
        score = 0.0
        sarcasm_type = "negative" # За замовчуванням сарказм несе негатив
        text_lower = text.lower()
        
        # 1. Позитивні слова, які часто використовуються саркастично
        positive_words = ["чудовий", "прекрасний", "найкращий", "супер", "клас", "ідеальний", "гарний", "геніально", "молодці"]
        
        # 2. Саркастичні слова-маркери
        sarcasm_markers = ["ага", "звісно", "авжеж", "ще б пак", "ну-ну", "прям"]
        
        # Перевірка позитивних слів у лапках: "супер" сервіс
        has_quotes_pos = any(f'"{word}"' in text_lower or f"'{word}'" in text_lower or f"«{word}»" in text_lower for word in positive_words)
        if has_quotes_pos:
            score += 0.5
            
        # Перевірка трикрапок після позитивних слів: чудовий сервіс...
        has_ellipsis_pos = ("..." in text) and any(word in text_lower for word in positive_words)
        if has_ellipsis_pos:
            score += 0.4
            
        # Явні маркери сарказму + позитивні слова: ага, звісно, найкращий
        has_marker = any(marker in text_lower for marker in sarcasm_markers)
        if has_marker and any(word in text_lower for word in positive_words):
            score += 0.6
            
        # Змішані емодзі (позитивний текст + негативний/саркастичний емодзі)
        sarcastic_emojis = ["🤦", "🙄", "🤡", "🤷", "🙃"]
        has_sarcastic_emoji = any(emoji in text for emoji in sarcastic_emojis)
        if has_sarcastic_emoji:
            score += 0.5
            
        # Надмірна пунктуація (?! або багато окликів з питаннями)
        if "?!" in text or "!?" in text:
            score += 0.3
            
        # 3. Аналіз на протиріччя (Contradictions)
        negative_words = ["жахливо", "жах", "кошмар", "капець", "відстій", "погано", "найгірш"]
        positive_phrases = ["чому я не знав", "тільки сюди", "тепер завжди", "перевершил", "знахідка", "найкраще що", "ніколи б не подумав"]
        negative_phrases = ["ніколи більше", "не прийду", "обходьте", "обходити", "зіпсован", "ноги моєї", "нікому не"]
        
        # Позитивний сарказм: "Жахливо... Чому я не знав про це раніше?"
        has_neg_word = any(w in text_lower for w in negative_words)
        has_pos_phrase = any(p in text_lower for p in positive_phrases)
        if has_neg_word and has_pos_phrase:
            score += 0.8
            sarcasm_type = "positive"
            
        # Негативний сарказм: "У вас так класно, ніколи більше сюди не прийду!"
        has_pos_word = any(w in text_lower for w in positive_words)
        has_neg_phrase = any(p in text_lower for p in negative_phrases)
        if has_pos_word and has_neg_phrase:
            score += 0.8
            sarcasm_type = "negative"
            
        return min(1.0, score), sarcasm_type

if __name__ == "__main__":
    try:
        processor = NLPProcessor()
        sample = "Цей продукт просто чудовий! Я дуже задоволений покупкою, 10/10."
        print(f"Оригінал: {sample}")
        print("Лемми:", processor.lemmatize(sample))
    except Exception as e:
        print(e)
