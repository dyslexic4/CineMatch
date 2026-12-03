"""Streamlit demo.  Run recsys.py first (creates artifacts.joblib), then:  streamlit run app.py"""
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource
def load():
    return joblib.load("artifacts.joblib")


A = load()
titles, genres = A["titles"], A["genres"]

st.title("🎬 Movie Recommender")
st.caption("MovieLens 1M · blend of rating-SVD, binary-SVD, ALS and BPR")
n = st.sidebar.slider("How many recommendations?", 5, 30, 10)


def show(movie_id, note=""):
    st.markdown(f"**{titles[movie_id]}**{note}  \n{genres[movie_id].replace('|', ' · ')}")


tab1, tab2 = st.tabs(["Existing user", "Pick movies you like"])

with tab1:
    uid = int(st.selectbox("User ID", A["user_ids"].tolist()))
    row = int(np.searchsorted(A["user_ids"], uid))
    left, right = st.columns(2)
    with left:
        st.subheader("Recently liked")
        for mid, rating in A["liked_history"].get(uid, []):
            show(mid, f" — {rating}★")
    with right:
        st.subheader("Recommended for them")
        for mid in A["top_recs"][row][:n]:
            show(int(mid))

with tab2:
    st.write("No account needed: pick a few movies and get similar ones "
             "(uses the learned movie vectors).")
    picked = st.multiselect("Movies you like", A["popular_titles"])
    if picked:
        ids = [A["title_to_id"][t] for t in picked]
        idx = [A["movie_index"][m] for m in ids]
        profile = A["item_emb"][idx].mean(axis=0)
        profile = profile / (np.linalg.norm(profile) + 1e-9)
        sims = A["item_emb"] @ profile
        sims[idx] = -np.inf
        inv = {v: k for k, v in A["movie_index"].items()}
        for i in np.argsort(-sims)[:n]:
            show(inv[int(i)], f" — similarity {sims[i]:.2f}")
