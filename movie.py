import streamlit as st
import pandas as pd
import requests
import pickle
import json

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="▶️",
    layout="wide"
)

# --------------------------------------------------
# Custom CSS
# --------------------------------------------------
st.markdown("""
<style>
/* Background */
.stApp {
    background: linear-gradient(to bottom, #111111, #000000);
}

/* Main Title */
.main-title {
    color: #E50914;
    text-align: center;
    font-size: 52px;
    font-weight: bold;
    margin-bottom: 20px;
}

/* General Text */
label, p, h3 {
    color: white !important;
}

/* Selectbox & Widgets Container */
div[data-baseweb="select"] > div {
    background-color: #1c1c1c !important;
    border: 2px solid #E50914 !important;
    border-radius: 10px !important;
}

/* Text inside Selectbox */
div[data-baseweb="select"] span {
    color: white !important;
}

/* Search Input Text */
input {
    color: white !important;
}

/* Dropdown Menu */
ul {
    background-color: #1c1c1c !important;
}

li {
    color: white !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #111111 !important;
    border-right: 1px solid #262626;
}

/* Button */
.stButton > button {
    background-color: #E50914;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: bold;
    font-size: 16px;
}

.stButton > button:hover {
    background-color: #ff2b2b;
    color: white;
}

/* Movie Titles */
.movie-title {
    text-align: center;
    color: white;
    font-size: 15px;
    font-weight: bold;
    margin-top: 8px;
    margin-bottom: 2px;
}

/* Movie Metadata (Year, Language, Rating, Genre) */
.movie-meta {
    text-align: center;
    color: #cccccc;
    font-size: 12px;
    line-height: 1.4;
}

.rating-badge {
    color: #ffcc00;
    font-weight: bold;
}

/* Recommendation Heading */
.recommend-heading {
    color: white;
    text-align: center;
    margin-top: 20px;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Load Movie Data & Cosine Similarity Matrix
# --------------------------------------------------
with open("movie_data.pkl", "rb") as file:
    movies, cosine_sim = pickle.load(file)

# --- DYNAMIC METADATA PATCHING FROM CSV ---
try:
    meta_df = pd.read_csv("tmdb_5000_movies.csv")
    
    id_to_date = dict(zip(meta_df['id'], meta_df['release_date']))
    id_to_lang = dict(zip(meta_df['id'], meta_df['original_language']))
    id_to_vote = dict(zip(meta_df['id'], meta_df['vote_average']))
    id_to_genres = dict(zip(meta_df['id'], meta_df['genres']))
    
    movies['raw_date'] = movies['movie_id'].map(id_to_date)
    movies['release_year'] = pd.to_datetime(movies['raw_date'], errors='coerce').dt.year
    movies['language'] = movies['movie_id'].map(id_to_lang).str.upper()
    movies['rating'] = movies['movie_id'].map(id_to_vote)
    movies['raw_genres'] = movies['movie_id'].map(id_to_genres)
except:
    if 'release_year' not in movies.columns:
        movies['release_year'] = 2010
    if 'language' not in movies.columns:
        movies['language'] = 'EN'
    if 'rating' not in movies.columns:
        movies['rating'] = 0.0
    movies['raw_genres'] = "[]"

def parse_genres(genre_item):
    if isinstance(genre_item, list):
        return genre_item
    try:
        genre_list = json.loads(genre_item)
        return [g['name'] for g in genre_list]
    except:
        if isinstance(genre_item, str):
            return [g.strip() for g in genre_item.split(',')]
        return []

movies['genre_list'] = movies['raw_genres'].apply(parse_genres)

movies['release_year'] = movies['release_year'].fillna(2010).astype(int)
movies['language'] = movies['language'].fillna('EN')
movies['rating'] = movies['rating'].fillna(0.0).astype(float)

# --------------------------------------------------
# Load & Process Actor Credits Data (DYNAMICALLY FILTERED)
# --------------------------------------------------
@st.cache_data
def get_actors_by_language(allowed_titles):
    try:
        credits_df = pd.read_csv("tmdb_5000_credits.csv")
        actor_movie_map = {}
        movie_set = set(allowed_titles)
        
        for idx, row in credits_df.iterrows():
            movie_title = row['title']
            if movie_title not in movie_set:
                continue
            
            try:
                cast_list = json.loads(row['cast'])
                for member in cast_list[:5]:
                    actor_name = member['name']
                    if actor_name not in actor_movie_map:
                        actor_movie_map[actor_name] = []
                    actor_movie_map[actor_name].append(movie_title)
            except:
                pass
                
        actor_movie_map = {k: v for k, v in actor_movie_map.items() if v}
        sorted_actors = sorted(list(actor_movie_map.keys()))
        return actor_movie_map, sorted_actors
    except:
        return {}, []

# --------------------------------------------------
# Recommendation Function
# --------------------------------------------------
def get_recommendations(title):
    try:
        idx = movies[movies["title"] == title].index[0]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        movie_indices = [i[0] for i in sim_scores[:11]]

        return movies.iloc[movie_indices][["title", "movie_id", "release_year", "language", "genre_list", "rating"]]
    except:
        return pd.DataFrame(columns=["title", "movie_id", "release_year", "language", "genre_list", "rating"])

# --------------------------------------------------
# Fetch Poster
# --------------------------------------------------
def fetch_poster(movie_id):
    api_key = "7b995d3c6fd91a2284b4ad8cb390c7b8"
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"
        response = requests.get(url)
        if response.status_code != 200:
            return None
        data = response.json()
        poster_path = data.get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
        return None
    except:
        return None

# --------------------------------------------------
# Title
# --------------------------------------------------
st.markdown(
    '<div class="main-title">▶️ Movie Recommendation System</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------
st.sidebar.header("▶️ Filter Results")

all_genres = set()
for g_list in movies['genre_list']:
    all_genres.update(g_list)
sorted_genres = sorted(list(all_genres))

if sorted_genres:
    selected_genres = st.sidebar.multiselect("Select Genres", options=sorted_genres, default=[])
else:
    selected_genres = []

year_range = st.sidebar.slider(
    "Select Year Range",
    min_value=1916,
    max_value=2026,
    value=(1916, 2026)
)
sort_order = st.sidebar.radio("Sort Timeline:", ("Highest Match Quality", "Newest to Oldest"))

# --------------------------------------------------
# MAIN INTERFACE: Search Mode Selector
# --------------------------------------------------
search_mode = st.radio(
    "🎯 Select Search Method:",
    ("Search by Movie Title", "Search by Actor Name", "Search by Language"),
    horizontal=True
)

selected_movie = None
current_lang_filter = None 
current_actor_filter = None
actor_movies_pool = []  

if search_mode == "Search by Movie Title":
    selected_movie = st.selectbox("🔍 Search and Select a Movie", movies["title"].values)

elif search_mode == "Search by Actor Name":
    available_languages = sorted(list(movies['language'].unique()))
    chosen_actor_lang = st.selectbox("🌐 Filter Actors by Language First:", available_languages, index=available_languages.index('EN') if 'EN' in available_languages else 0)
    
    allowed_lang_movies = movies[movies['language'] == chosen_actor_lang]["title"].values
    lang_actor_map, lang_sorted_actors = get_actors_by_language(allowed_lang_movies)
    
    selected_actor = st.selectbox("👨‍🎤 Search and Select an Actor", lang_sorted_actors if lang_sorted_actors else ["No actors found"])
    current_actor_filter = selected_actor
    
    actor_movies_pool = lang_actor_map.get(selected_actor, [])
    selected_movie = st.selectbox(f"🎬 Select a Movie starring {selected_actor}", actor_movies_pool if actor_movies_pool else ["No movies found"])

elif search_mode == "Search by Language":
    available_languages = sorted(list(movies['language'].unique()))
    selected_lang = st.selectbox("🌐 Choose Language Code", available_languages)
    current_lang_filter = selected_lang  
    
    lang_filtered_movies = movies[movies['language'] == selected_lang]["title"].values
    selected_movie = st.selectbox(f"🎬 Select a Movie in language '{selected_lang}'", lang_filtered_movies if len(lang_filtered_movies) > 0 else ["No movies found"])

# --------------------------------------------------
# Recommendation Button Execution
# --------------------------------------------------
if st.button("Recommend Movies"):
    if selected_movie in ["No movies found", "No actors found"] or not selected_movie:
        st.warning("Please select a valid movie first!")
    else:
        rec_pool = get_recommendations(selected_movie)

        if not rec_pool.empty:
            # 1. Filter by Year Bounds
            rec_pool = rec_pool[
                (rec_pool['release_year'] >= year_range[0]) & 
                (rec_pool['release_year'] <= year_range[1])
            ]

            # 2. Strict Language Enforcement (Language Search Mode)
            if search_mode == "Search by Language" and current_lang_filter is not None:
                rec_pool = rec_pool[rec_pool['language'] == current_lang_filter]

            # 3. Strict Actor Enforcement (Actor Search Mode)
            if search_mode == "Search by Actor Name" and current_actor_filter is not None:
                rec_pool = rec_pool[rec_pool['title'].isin(actor_movies_pool)]

            # 4. Filter by Genres
            if selected_genres:
                rec_pool = rec_pool[rec_pool['genre_list'].apply(lambda items: any(g in items for g in selected_genres))]

            # 5. Sort Layout
            if sort_order == "Newest to Oldest":
                rec_pool = rec_pool.sort_values(by="release_year", ascending=False)

            recommendations = rec_pool.head(10)
        else:
            recommendations = pd.DataFrame()

        # Render Output Cards Layout
        if recommendations.empty:
            st.error("❌ No matching movies found! Please broaden your timeline or genre filters.")
        else:
            st.markdown(
                '<h3 class="recommend-heading">Top Recommended Movies</h3>',
                unsafe_allow_html=True
            )
            
            rec_list = recommendations.to_dict('records')
            num_recommendations = len(rec_list)
            
            for i in range(0, num_recommendations, 5):
                cols = st.columns(5)
                for col, j in zip(cols, range(i, i + 5)):
                    if j < num_recommendations:
                        movie = rec_list[j]
                        movie_title = movie["title"]
                        movie_id = movie["movie_id"]
                        movie_year = movie["release_year"]
                        movie_lang = movie["language"]
                        movie_rate = movie["rating"]
                        movie_genres = movie["genre_list"]

                        genre_str = ", ".join(movie_genres) if movie_genres else "N/A"
                        poster_url = fetch_poster(movie_id)

                        with col:
                            try:
                                if poster_url:
                                    st.image(poster_url, use_container_width=True)
                                else:
                                    st.image("https://via.placeholder.com/300x450?text=No+Poster", use_container_width=True)
                            except TypeError:
                                if poster_url:
                                    st.image(poster_url, use_column_width=True)
                                else:
                                    st.image("https://via.placeholder.com/300x450?text=No+Poster", use_column_width=True)

                            st.markdown(
                                f'<div class="movie-title">{movie_title}</div>',
                                unsafe_allow_html=True
                            )
                            
                            st.markdown(
                                f'<div class="movie-meta">{movie_year} | {movie_lang} | <span class="rating-badge">⭐ {movie_rate:.1f}</span><br><span style="color:#999999;">{genre_str}</span></div>',
                                unsafe_allow_html=True
                            )

 