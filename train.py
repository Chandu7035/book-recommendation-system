import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.metrics.pairwise import cosine_similarity

import pickle

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("books.csv")

# ==========================================
# TAKE MORE ROWS
# ==========================================

df = df.head(5000)

# ==========================================
# KEEP IMPORTANT COLUMNS
# ==========================================

df = df[[

    "title",

    "authors",

    "average_rating"
]]

# ==========================================
# REMOVE NULL VALUES
# ==========================================

df.dropna(inplace=True)

# ==========================================
# CREATE GENRES
# ==========================================

genres = []

for title in df["title"]:

    t = str(title).lower()

    # ======================================
    # PROGRAMMING
    # ======================================

    if any(word in t for word in [

        "python",

        "java",

        "coding",

        "programming",

        "algorithm",

        "computer",

        "machine learning",

        "artificial intelligence",

        "data science",

        "software",

        "developer",

        "hacking",

        "cyber",

        "code",

        "web",

        "database",

        "linux",

        "network",

        "cloud",

        "flask",

        "django",

        "react",

        "javascript",

        "c++",

        "c#"

    ]):

        genres.append("Programming")

    # ======================================
    # FANTASY
    # ======================================

    elif any(word in t for word in [

        "harry",

        "magic",

        "dragon",

        "fantasy",

        "wizard",

        "witch",

        "kingdom",

        "throne",

        "sword"

    ]):

        genres.append("Fantasy")

    # ======================================
    # ROMANCE
    # ======================================

    elif any(word in t for word in [

        "love",

        "romance",

        "heart",

        "kiss",

        "relationship",

        "wedding"

    ]):

        genres.append("Romance")

    # ======================================
    # BUSINESS
    # ======================================

    elif any(word in t for word in [

        "money",

        "rich",

        "business",

        "finance",

        "investment",

        "success",

        "startup"

    ]):

        genres.append("Business")

    # ======================================
    # MYSTERY
    # ======================================

    elif any(word in t for word in [

        "murder",

        "crime",

        "mystery",

        "detective",

        "killer",

        "investigation"

    ]):

        genres.append("Mystery")

    # ======================================
    # GENERAL
    # ======================================

    else:

        genres.append("General")

# ==========================================
# ADD GENRE COLUMN
# ==========================================

df["genre"] = genres

# ==========================================
# CREATE TAGS
# ==========================================

df["tags"] = (

    df["title"].astype(str)

    + " "

    + df["authors"].astype(str)

    + " "

    + df["genre"].astype(str)
)

# ==========================================
# VECTORIZE
# ==========================================

cv = CountVectorizer(

    max_features=10000,

    stop_words="english"
)

vectors = cv.fit_transform(

    df["tags"]
).toarray()

# ==========================================
# SIMILARITY MATRIX
# ==========================================

similarity = cosine_similarity(vectors)

# ==========================================
# SAVE FILES
# ==========================================

pickle.dump(

    df,

    open("books.pkl", "wb")
)

pickle.dump(

    similarity,

    open("similarity.pkl", "wb")
)

print("Book Recommendation Model Ready")
