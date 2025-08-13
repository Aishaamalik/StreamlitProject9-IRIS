import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.figure_factory as ff
import plotly.express as px

# Page setup
st.set_page_config(page_title="🌸 Iris Explorer", layout="wide")

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv("IRIS.csv")

df = load_data()

# Sidebar
st.sidebar.title("🌿 Filter Data")
species = st.sidebar.multiselect("Choose species to include:", df['species'].unique(), default=df['species'].unique())
df_filtered = df[df['species'].isin(species)]

st.title("🌸 Iris Dataset Dashboard")
st.markdown("Explore patterns, visualize relationships, and run models on the classic Iris dataset.")

# Section 1: Overview
with st.expander("🔍 Dataset Overview", expanded=True):
    st.subheader("1. Dataset Preview")
    st.dataframe(df_filtered, use_container_width=True)

    st.subheader("2. Key Stats")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", df_filtered.shape[0])
    col2.metric("Features", df_filtered.shape[1] - 1)
    col3.metric("Species Count", df_filtered['species'].nunique())

# Section 2: Summary Stats
with st.expander("📊 Summary Statistics", expanded=False):
    st.write(df_filtered.describe())

# Section 3: Visualizations
with st.expander("📈 Visual Exploration", expanded=False):
    st.subheader("Correlation Heatmap")
    fig_heat, ax = plt.subplots()
    sns.heatmap(df_filtered.iloc[:, :-1].corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig_heat)

    st.subheader("Pairplot")
    st.markdown("This chart may take a second ⏳...")
    fig_pair = sns.pairplot(df_filtered, hue='species')
    st.pyplot(fig_pair)

# Section 4: PCA
with st.expander("🧬 PCA (Dimensionality Reduction)", expanded=False):
    X = df_filtered.iloc[:, :-1]
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(X_scaled)
    df_pca = pd.DataFrame(pca_result, columns=["PC1", "PC2"])
    df_pca["species"] = df_filtered["species"].values

    fig_pca = px.scatter(df_pca, x="PC1", y="PC2", color="species",
                         title="PCA - 2D Projection", template="plotly_white")
    st.plotly_chart(fig_pca, use_container_width=True)

# Section 5: KMeans
with st.expander("📌 K-Means Clustering", expanded=False):
    k = st.slider("Select number of clusters (k)", 2, 5, 3)
    kmeans = KMeans(n_clusters=k, random_state=42)
    df_pca['cluster'] = kmeans.fit_predict(df_pca[["PC1", "PC2"]])

    fig_cluster = px.scatter(df_pca, x="PC1", y="PC2", color=df_pca['cluster'].astype(str),
                             title="K-Means Clustering on PCA", template="plotly_dark")
    st.plotly_chart(fig_cluster, use_container_width=True)

# Section 6: Classification
with st.expander("🧪 Classification Model", expanded=False):
    st.markdown("Using **Logistic Regression** to classify species")

    y = df_filtered["species"]
    y_encoded = y.astype('category').cat.codes
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.success(f"Model Accuracy: **{acc:.2%}**")

    st.subheader("Classification Report")
    st.dataframe(pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose())

    st.subheader("Confusion Matrix")
    conf_mat = confusion_matrix(y_test, y_pred)
    labels = y.astype('category').cat.categories
    fig_conf = ff.create_annotated_heatmap(
        z=conf_mat, x=list(labels), y=list(labels), colorscale="Mint"
    )
    st.plotly_chart(fig_conf)

# Section 7: Export
with st.expander("💾 Export Data", expanded=False):
    export_option = st.radio("Export format", ["Filtered Raw Dataset", "PCA Reduced Dataset"])
    if export_option == "Filtered Raw Dataset":
        csv = df_filtered.to_csv(index=False).encode()
        st.download_button("Download Filtered CSV", csv, "filtered_iris.csv", "text/csv")
    else:
        csv = df_pca.to_csv(index=False).encode()
        st.download_button("Download PCA CSV", csv, "pca_iris.csv", "text/csv")
