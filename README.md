# 🎬 Movie Recommendation System (Content-Based Filtering)

A content-based Movie Recommendation System built using Natural Language Processing (NLP) techniques and cosine similarity to recommend movies based on textual metadata.

This project demonstrates practical implementation of text vectorization, similarity computation, and recommendation logic using Scikit-learn.

---

## 📌 Project Overview

The goal of this project is to build a movie recommendation engine that suggests similar movies based on their content (genre + overview).

Instead of relying on user ratings (collaborative filtering), this system analyzes textual features of movies and recommends titles with similar characteristics.

---

## 🧠 Problem Statement

How can we recommend movies to users based solely on movie metadata such as genre and plot overview?

This project implements a **content-based filtering approach** that:

* Extracts textual features from movie descriptions
* Converts text into numerical vectors
* Computes similarity scores between movies
* Returns the most similar movies for a given title

---

## 📂 Dataset

The dataset (`dataset.csv`) contains the following relevant columns:

* `id` – Movie ID
* `title` – Movie title
* `genre` – Movie genre
* `overview` – Plot summary

To create meaningful features:

```python
movies['tags'] = movies['genre'] + movies['overview']
```

The `tags` column combines genre and overview into a single textual feature for modeling.

---

## 🔧 Data Preprocessing

1. Selected relevant columns:

   * `id`
   * `title`
   * `tags`

2. Removed unnecessary columns (`genre`, `overview`) after feature construction.

3. Converted text data to string format to ensure compatibility with vectorization.

---

## 🧮 Feature Engineering (Text Vectorization)

We used **Bag-of-Words representation** with Scikit-learn's `CountVectorizer`.

```python
CountVectorizer(max_features=10000, stop_words='english')
```

### Why CountVectorizer?

* Converts text into numerical feature vectors
* Limits vocabulary to top 10,000 frequent words
* Removes English stopwords to reduce noise

This transforms each movie into a high-dimensional vector representation.

---

## 📐 Similarity Computation

We compute pairwise similarity between movie vectors using:

```python
cosine_similarity(vec)
```

### Why Cosine Similarity?

* Measures similarity between vector directions
* Works well for high-dimensional sparse data
* Commonly used in NLP and recommendation systems

The result is a similarity matrix where:

* Each row represents a movie
* Each value represents similarity score with another movie

---

## 🤖 Recommendation Logic

A custom recommendation function:

```python
def recommend(movie):
    index = new_df[new_df['title'] == movie].index[0]
    dist = sorted(
        list(enumerate(sim[index])),
        reverse=True,
        key=lambda vector: vector[1]
    )
    for i in dist[0:5]:
        print(new_df.iloc[i[0]].title)
```

### Workflow:

1. Find index of input movie
2. Retrieve similarity scores
3. Sort in descending order
4. Return top 5 most similar movies

---

## 📊 Example Usage

```python
recommend('Twilight')
```

Output:

* Top 5 most similar movies based on genre + overview similarity

---

## 🏗 System Architecture

```
Raw Movie Data
       ↓
Text Combination (Genre + Overview)
       ↓
CountVectorizer (Bag-of-Words)
       ↓
Cosine Similarity Matrix
       ↓
Top-N Recommendation
```

---

## 💡 Key Insights

* Content-based systems do not require user interaction history
* Text preprocessing quality significantly affects recommendation accuracy
* Cosine similarity performs well in high-dimensional NLP spaces
* Feature engineering is critical in recommendation systems

---

## ⚠️ Limitations

* No personalization (same input always produces same output)
* No collaborative filtering (ignores user behavior)
* Bag-of-Words ignores semantic meaning (no word embeddings)
* Scalability challenges for very large datasets

---

## 🚀 Possible Improvements

* Implement TF-IDF instead of CountVectorizer
* Use word embeddings (Word2Vec, GloVe, BERT)
* Add collaborative filtering for hybrid system
* Deploy as a web app using Streamlit or Flask
* Optimize similarity computation for large-scale data

---

## 🛠 Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Jupyter Notebook

---

## ▶️ How to Run

1. Clone this repository
2. Install dependencies:

```bash
pip install pandas numpy scikit-learn
```

3. Place `dataset.csv` in the project directory
4. Run the Jupyter notebook

---

## 📌 What This Project Demonstrates

* NLP feature engineering
* Vector space modeling
* Similarity-based recommendation systems
* Practical Scikit-learn implementation
* Clean ML pipeline construction
