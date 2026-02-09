import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


df = pd.read_csv("spam.csv", encoding="latin-1")
x = df["text"]
y = df["label"]

print("the text data:", x)
print("the label data:", y)


vectorizer = TfidfVectorizer()
x_vectorized = vectorizer.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(
    x_vectorized, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(x_train, y_train)

ypred = model.predict(x_test)
accuracy = accuracy_score(y_test, ypred)
print("Accuracy:", accuracy)


email = ["Congratulations! You won a free gift"]
email_vec = vectorizer.transform(email)

print(model.predict(email_vec))  # spam / ham
email = ["Hey, how are you doing?"]
email_vec = vectorizer.transform(email)
print(model.predict(email_vec))  # spam / ham
