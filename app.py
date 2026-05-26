from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# LOAD FILES

books = pickle.load(open("books.pkl", "rb"))
similarity = pickle.load(open("similarity.pkl", "rb"))

# RECOMMEND FUNCTION

def recommend(book_name, min_rating, genre):

    recommendations = []

    # ==========================================
    # SEARCH BOOK LOGIC
    # ==========================================

    if book_name.strip() != "":

        matches = books[
            books["title"]
            .str.lower()
            .str.contains(book_name.lower())
        ]

        if matches.empty():

            return []

        index = matches.index[0]

        distances = similarity[index]

        books_list = sorted(

            list(enumerate(distances)),

            key=lambda x: x[1],

            reverse=True

        )[1:20]

        for i in books_list:

            row = books.iloc[i[0]]

            if (
                row["average_rating"] >= min_rating
                and
                (
                    genre == "All"
                    or
                    row["genre"].lower() == genre.lower()
                )
            ):

                recommendations.append({

                    "title": row["title"],

                    "author": row["authors"],

                    "rating": round(
                        row["average_rating"],
                        2
                    ),

                    "genre": row["genre"]
                })

    # ==========================================
    # FILTER ONLY LOGIC
    # ==========================================

    else:

        filtered = books[
            books["average_rating"] >= min_rating
        ]

        if genre != "All":

            filtered = filtered[
                filtered["genre"]
                .str.lower()
                == genre.lower()
            ]

        filtered = filtered.sort_values(

            by="average_rating",

            ascending=False
        )

        for _, row in filtered.head(12).iterrows():

            recommendations.append({

                "title": row["title"],

                "author": row["authors"],

                "rating": round(
                    row["average_rating"],
                    2
                ),

                "genre": row["genre"]
            })

    return recommendations

# HOME PAGE

@app.route("/", methods=["GET", "POST"])

def home():

    recommendations = []

    if request.method == "POST":

        book = request.form["book"]

        rating = float(
            request.form["rating"]
        )

        genre = request.form["genre"]

        recommendations = recommend(

            book,

            rating,

            genre
        )

    return render_template(

        "index.html",

        recommendations=recommendations
    )

# RUN APP

if __name__ == "__main__":

    app.run(debug=True)
