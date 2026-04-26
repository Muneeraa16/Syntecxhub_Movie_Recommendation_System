import pandas as pd
import ast
from collections import Counter
import math

# Load dataset
df = pd.read_csv("movies.csv")

# Convert JSON columns
def convert(text):
    L = []
    try:
        for i in ast.literal_eval(text):
            L.append(i['name'])
    except:
        return []
    return L

df['genres'] = df['genres'].apply(convert)
df['keywords'] = df['keywords'].apply(convert)
df['overview'] = df['overview'].fillna('')

# Combine features into words list
def combine(row):
    return row['genres'] + row['keywords'] + row['overview'].split()

df['combined'] = df.apply(combine, axis=1)

# Convert to word frequency (like vector)
def text_to_vector(text):
    return Counter(text)

vectors = df['combined'].apply(text_to_vector)

# Cosine similarity (manual)
def cosine_sim(v1, v2):
    intersection = set(v1.keys()) & set(v2.keys())
    num = sum([v1[x] * v2[x] for x in intersection])

    sum1 = sum([v1[x]**2 for x in v1.keys()])
    sum2 = sum([v2[x]**2 for x in v2.keys()])

    denom = math.sqrt(sum1) * math.sqrt(sum2)
    
    if not denom:
        return 0.0
    else:
        return num / denom

# Recommendation function
def recommend(movie):
    movie = movie.lower()

    if movie not in df['title'].str.lower().values:
        print("\n❌ Movie not found")
        return

    idx = df[df['title'].str.lower() == movie].index[0]
    scores = []

    for i in range(len(df)):
        score = cosine_sim(vectors[idx], vectors[i])
        scores.append((i, score))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:10]

    print(f"\n🎬 Top recommendations for '{movie.title()}':\n")
    for i in scores:
        print("👉", df.iloc[i[0]].title)

# CLI
print("🎬 Movie Recommendation System")
movie_name = input("Enter movie name: ")
recommend(movie_name)