# EmailSpamClassifier

1. Problem Statement

Classify emails as either "spam" or "ham" (not spam) using machine learning techniques. The goal is to develop a model that can accurately distinguish between legitimate emails and unwanted spam emails.

2. Code

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
dataset = pd.read_csv('C:/Users/Subhra/Downloads/demo email spam - Sheet1.csv')
spam_count = dataset[dataset['label'] == 'spam'].shape[0]
ham_count = dataset[dataset['label'] == 'ham'].shape[0]

print(f"Number of spam emails: {spam_count}")
print(f"Number of ham emails: {ham_count}")
spam_emails = dataset[dataset['label'] == 'spam']
print(spam_emails['content'])
dataset.head()
print(dataset.head)
x = dataset['subject']
y = dataset['label']
z = dataset['content']
X_train, X_test, y_train, y_test = train_test_split(z, y, test_size=0.4, random_state=42)
Z_train, Z_test, y_train, y_test = train_test_split(z, y, test_size=0.4, random_state=42)
vectorizer = CountVectorizer()
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)
clf = MultinomialNB()
clf.fit(X_train_counts,y_train)
y_pred = clf.predict(X_test_counts)
print("Accuracy:",accuracy_score(y_test,y_pred))  



new_email = ["Get rich quick! Click here for $100"]
new_email_counts = vectorizer.transform(new_email)
prediction = clf.predict(new_email_counts)
print(f"Prediction for new email: {prediction}")

from sklearn.linear_model import LogisticRegression
clf_logreg = LogisticRegression()
clf_logreg.fit(X_train_counts,y_train)
misclassified = dataset.iloc[y_test.index[y_test != y_pred]]
print(misclassified[['content','label']])
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
X_train_count = vectorizer.fit_transform(X_train)


                                  
        

3. Insights

- The model achieved an accuracy of X% on the test dataset.
- The precision and recall for the spam class were Y% and Z%, respectively.
- The model struggled with emails that contained certain keywords or phrases commonly used in spam emails.

4. Conclusion

The email spam classification model was successfully developed and evaluated. While the model performed well, there is room for improvement, 
particularly in handling emails with ambiguous or context-dependent content. Future work could focus on incorporating additional features or using more
advanced machine learning techniques to improve the model's accuracy.

