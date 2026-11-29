import pandas as pd
import numpy as np
import streamlit as st
from urllib.parse import quote_plus
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

# ---------------- 1. TẢI VÀ CHUẨN BỊ DỮ LIỆU ----------------
@st.cache_data
def load_data():
    ratings = pd.read_csv('ratings.csv')
    movies = pd.read_csv('movies.csv')
    
    train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)
    user_item_matrix = train_data.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    
    knn_model = NearestNeighbors(metric='cosine', algorithm='brute')
    knn_model.fit(user_item_matrix.values)
    
    all_genres = set()
    for genres in movies['genres'].dropna().str.split('|'):
        all_genres.update(genres)
    all_genres.discard('(no genres listed)')
    sorted_genres = sorted(list(all_genres))
    
    stats = train_data.groupby('movieId').agg(
        rating_count=('rating', 'count'),
        rating_mean=('rating', 'mean')
    )
    
    return ratings, movies, train_data, user_item_matrix, knn_model, sorted_genres, stats

ratings_df, movies_df, train_df, matrix, knn, genre_list, movie_stats = load_data()

def get_movie_titles(movie_ids, movies_df):
    return movies_df[movies_df['movieId'].isin(movie_ids)][['movieId', 'title', 'genres']].copy()

# Hàm hiển thị bảng HTML chuẩn không bị lệch cột + thêm nút tìm kiếm
def display_movie_table(df):
    df_display = df.copy()
    df_display['Tìm kiếm'] = df_display['title'].apply(
        lambda t: f'<a href="https://www.google.com/search?q={quote_plus(str(t) + " movie")}" target="_blank">Tìm phim</a>'
    )
    
    # Thêm class="movie-table" để CSS chỉ áp dụng cho bảng này
    html_table = df_display.to_html(index=False, escape=False, classes='movie-table')
    
    # Tùy chỉnh độ rộng từng cột và chiều cao hàng bằng CSS
    custom_css =
    <style>
        .movie-table {
            width: 100%;               /* Bảng rộng hết khung hiển thị */
            border-collapse: collapse;
        }
        .movie-table th, .movie-table td {
            padding: 10px 12px;        /* Chỉnh độ cao (10px) và khoảng trống hai bên (12px) */
            text-align: left;          /* Căn lề trái cho gọn */
        }
        /* Chỉnh độ rộng cụ thể cho từng cột (tổng nên bằng 100%) */
        .movie-table th:nth-child(1), .movie-table td:nth-child(1) { width: 10%; }
        .movie-table th:nth-child(2), .movie-table td:nth-child(2) { width: 45%; }
        .movie-table th:nth-child(3), .movie-table td:nth-child(3) { width: 30%; }
        .movie-table th:nth-child(4), .movie-table td:nth-child(4) { width: 15%; }
    </style>
    
    st.markdown(custom_css + html_table, unsafe_allow_html=True)

# ---------------- 2. CÁC PHƯƠNG PHÁP GỢI Ý ----------------

def get_popular_movies(stats, movies_df, min_ratings=50, top_n=10):
    popular = stats[stats['rating_count'] >= min_ratings].sort_values(by='rating_mean', ascending=False).head(top_n)
    return get_movie_titles(popular.index.tolist(), movies_df)

def get_cf_recommendations(user_id, matrix, model, movies_df, top_n=10):
    if user_id not in matrix.index:
        return None 
    
    user_index = matrix.index.get_loc(user_id)
    distances, indices = model.kneighbors(matrix.iloc[user_index, :].values.reshape(1, -1), n_neighbors=6)
    
    similar_users_indices = indices.flatten()[1:]
    similar_users_movies = matrix.iloc[similar_users_indices]
    
    movie_scores = similar_users_movies.mean(axis=0)
    user_seen_movies = matrix.iloc[user_index]
    movie_scores = movie_scores[user_seen_movies == 0]
    
    top_movie_ids = movie_scores.nlargest(top_n).index.tolist()
    return get_movie_titles(top_movie_ids, movies_df)

def get_genre_recommendations(selected_genres, movies_df, stats, top_n=10):
    pattern = '|'.join(selected_genres)
    filtered_movies = movies_df[movies_df['genres'].str.contains(pattern, case=False, na=False)]
    merged = pd.merge(filtered_movies, stats, on='movieId')
    top_movies = merged[merged['rating_count'] >= 20].sort_values(by='rating_mean', ascending=False).head(top_n)
    return top_movies[['movieId', 'title', 'genres']].copy()

# ---------------- 3. GIAO DIỆN STREAMLIT ----------------
st.title("🎬 Movie Recommender Mini")
st.write("Hệ thống gợi ý phim xử lý cả cá nhân hóa (KNN) và bài toán Cold-Start.")

st.sidebar.header("Tùy chọn User")
user_type = st.sidebar.radio("Phân loại người dùng:", ["Người dùng đã có dữ liệu", "Người dùng mới"])

if user_type == "Người dùng đã có dữ liệu":
    user_list = sorted(matrix.index.tolist())
    selected_user = st.sidebar.selectbox("Chọn User ID:", user_list)
else:
    selected_genres = st.sidebar.multiselect("Chọn thể loại yêu thích của bạn:", genre_list, default=["Action", "Sci-Fi"])

if st.button("Lấy danh sách gợi ý"):
    st.markdown("---")
    
    if user_type == "Người dùng đã có dữ liệu":
        st.subheader(f"Gợi ý cá nhân hóa cho User ID: {selected_user}")
        cf_recs = get_cf_recommendations(selected_user, matrix, knn, movies_df, top_n=10)
        
        if cf_recs is not None and not cf_recs.empty:
            display_movie_table(cf_recs)
        else:
            st.info("Chưa đủ dữ liệu.")
            
    else:
        st.subheader(f"Gợi ý theo thể loại: {', '.join(selected_genres)}")
        if selected_genres:
            genre_recs = get_genre_recommendations(selected_genres, movies_df, movie_stats, top_n=10)
            if not genre_recs.empty:
                display_movie_table(genre_recs)
            else:
                st.warning("Không tìm thấy phim phù hợp với thể loại này hoặc chưa đủ lượt đánh giá.")
        else:
            st.warning("Vui lòng chọn ít nhất một thể loại từ menu bên trái.")
            
    st.markdown("---")
    st.subheader("Gợi ý phim thịnh hành chung (Popularity Baseline)")
    pop_recs = get_popular_movies(movie_stats, movies_df, top_n=10)
    display_movie_table(pop_recs)
