from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from faq_data import faqs
import re

questions = list(faqs.keys())

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

print("===== FAQ CHATBOT =====")
print("Type 'exit' to quit")

while True:

    user_question = input("\nYou: ")

    if user_question.lower() == "exit":
        print("Bot: Goodbye!")
        break

    processed_user = preprocess(user_question)

    user_vector = vectorizer.transform([processed_user])

    similarity = cosine_similarity(
        user_vector,
        question_vectors
    )

    best_match_index = similarity.argmax()

    best_question = questions[best_match_index]

    answer = faqs[best_question]

    print("Bot:", answer)