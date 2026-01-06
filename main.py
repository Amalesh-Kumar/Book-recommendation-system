import matplotlib
matplotlib.use("Agg")   # <<< FIX: Disable Tkinter GUI backend

from fuzzywuzzy import process

from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA

# MODELS
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.cluster import KMeans

import os
os.makedirs("plots", exist_ok=True)


# ------------------------------------------------
# 1. LOAD DATA (with User-ID, ISBN, Rating)
# ------------------------------------------------
books = pd.read_csv("data/BX-Books.csv", sep=";", on_bad_lines="skip", encoding="latin-1")
ratings = pd.read_csv("data/BX-Book-Ratings.csv", sep=";", on_bad_lines="skip", encoding="latin-1")

# speed boost
books = books.head(20000)
ratings = ratings.head(60000)

print("\n➡️ FIRST 5 ROWS OF BOOKS:")
print(books[["ISBN", "Book-Title", "Book-Author"]].head())

print("\n➡️ FIRST 5 ROWS OF RATINGS:")
print(ratings.head())


# ------------------------------------------------
# 2. PREPARE TARGET LABEL
# ------------------------------------------------
books["Book-Title"] = books["Book-Title"].fillna("")

avg_rating = ratings.groupby("ISBN")["Book-Rating"].mean()
books = books.merge(avg_rating, on="ISBN", how="left")
books["Book-Rating"] = books["Book-Rating"].fillna(0)

books["Popular"] = books["Book-Rating"].apply(lambda x: 1 if x >= 6 else 0)
y = books["Popular"]


# ------------------------------------------------
# 3. TF-IDF
# ------------------------------------------------
tfidf = TfidfVectorizer(stop_words="english", max_features=2000)
X = tfidf.fit_transform(books["Book-Title"])


# ------------------------------------------------
# 4. TRAIN–TEST SPLIT
# ------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ------------------------------------------------
# 5. TRAIN MODELS
# ------------------------------------------------
models = {
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(max_depth=10),
    "Gradient Boosting": GradientBoostingClassifier()
}

preds = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds[name] = model.predict(X_test)


# ------------------------------------------------
# 6. PRINT METRICS
# ------------------------------------------------
def print_scores():
    print("\n📌 MODEL PERFORMANCE METRICS")
    for name, pred in preds.items():
        print(f"\n🔹 {name}")
        print("Accuracy :", accuracy_score(y_test, pred))
        print("Precision:", precision_score(y_test, pred))
        print("Recall   :", recall_score(y_test, pred))
        print("F1 Score :", f1_score(y_test, pred))

print_scores()


# ------------------------------------------------
# 7. SAVE CONFUSION MATRICES
# ------------------------------------------------
def save_cm(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.savefig(f"plots/{name}_confusion.png")
    plt.close()

print("\n📌 Saving Confusion Matrices…")
for name in models.keys():
    save_cm(name, y_test, preds[name])


# ------------------------------------------------
# 8. SAVE ROC CURVES
# ------------------------------------------------
def save_roc(name, model):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
    plt.plot([0,1],[0,1],"--")
    plt.title(f"{name} ROC Curve")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.legend()
    plt.savefig(f"plots/{name}_roc.png")
    plt.close()

print("\n📌 Saving ROC Curves…")
for name, model in models.items():
    if hasattr(model, "predict_proba"):
        save_roc(name, model)


# ------------------------------------------------
# 9. SAVE COMPARISON GRAPH
# ------------------------------------------------
accuracy = [accuracy_score(y_test, preds[n]) for n in models]
precision = [precision_score(y_test, preds[n]) for n in models]
recall = [recall_score(y_test, preds[n]) for n in models]
f1 = [f1_score(y_test, preds[n]) for n in models]

x = np.arange(len(models))
width = 0.2

plt.figure(figsize=(10, 6))
plt.bar(x - width*1.5, accuracy, width, label="Accuracy")
plt.bar(x - width*0.5, precision, width, label="Precision")
plt.bar(x + width*0.5, recall, width, label="Recall")
plt.bar(x + width*1.5, f1, width, label="F1 Score")
plt.xticks(x, models.keys())
plt.title("Model Comparison")
plt.legend()
plt.savefig("plots/comparison.png")
plt.close()

print("\n📌 Saved Model Comparison Graph!")


# ------------------------------------------------
# 10. KMEANS + PCA CLUSTERING
# ------------------------------------------------
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X)

print("\n📌 KMeans Clustering Completed!")
print("Cluster Labels Sample:", kmeans.labels_[:20])

sample = X[:2000]
sample_labels = kmeans.labels_[:2000]
pca = PCA(n_components=2)
pca_data = pca.fit_transform(sample.toarray())

plt.figure(figsize=(8, 6))
plt.scatter(pca_data[:,0], pca_data[:,1], c=sample_labels, cmap="viridis", s=10)
plt.title("KMeans Clusters (PCA)")
plt.savefig("plots/kmeans_pca.png")
plt.close()


# ------------------------------------------------
# 11. BOOK RECOMMENDER
# ------------------------------------------------


def recommend_book(title):
    # ---------- 1. Find closest matching title ----------
    all_titles = books["Book-Title"].tolist()
    best_match, score = process.extractOne(title, all_titles)

    if score < 60:   # too different
        print(f"\n❌ No similar book found for: {title}")
        return
    
    print(f"\n🔍 You searched for: {title}")
    print(f"✅ Closest match found: {best_match}  (Match score: {score})")

    # index of matched book
    idx = books[books["Book-Title"] == best_match].index[0]

    # vector of this book
    book_vec = X[idx]

    # find cluster
    cluster = kmeans.labels_[idx]
    cluster_indices = np.where(kmeans.labels_ == cluster)[0]

    # compute similarity inside cluster
    cluster_vectors = X[cluster_indices]
    sims = cosine_similarity(book_vec, cluster_vectors).flatten()

    # get top 10 similar
    top_indices = sims.argsort()[::-1][1:11]
    recommended_indices = cluster_indices[top_indices]

    print("\n📚 Recommended Books:")
    print("------------------------------------")
    print(books.loc[recommended_indices, ["Book-Title", "Book-Author"]])

print("\n📌 Enter a book title to get recommendations:")
user_input = input("Book Title: ")

recommend_book(user_input)
