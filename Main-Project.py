"""
Streamlit ML Playground (Plotly 3D Interactive)
Single-file Streamlit app with dynamic interactive 3D Plotly visualizations.
- Sidebar: Supervised / Unsupervised -> algorithm -> dataset or upload
- PCA: optional projection to 2D/3D
- Interactive Plotly 3D scatter and surface/plane visuals
- Supervised: Linear Regression (3D plane), Logistic Regression, SVM, RandomForest (decision surface using PCA-reduced features)
- Unsupervised: KMeans, Agglomerative, DBSCAN with PCA 3D cluster viz

Usage:
- Save this file as streamlit_ml_playground_plotly.py
- Install deps: pip install streamlit scikit-learn pandas plotly numpy matplotlib seaborn
- Run: streamlit run streamlit_ml_playground_plotly.py

This file intentionally keeps everything in one file and focuses on robustness and interactivity.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (r2_score, mean_squared_error, accuracy_score, classification_report,
                             confusion_matrix, silhouette_score)
import plotly.express as px
import plotly.graph_objects as go
import io

st.set_page_config(layout='wide', page_title='Streamlit ML Playground (Interactive 3D)')

# ----------------------- Helpers -----------------------
@st.cache_data
def load_dataset(name):
    # return pandas DataFrame with target if available
    if name == 'Iris (classification)':
        data = datasets.load_iris(as_frame=True)
        df = data.frame.copy()
        df['target'] = data.target
        return df
    if name == 'Wine (classification)':
        data = datasets.load_wine(as_frame=True)
        df = data.frame.copy()
        df['target'] = data.target
        return df
    if name == 'Diabetes (regression)':
        data = datasets.load_diabetes(as_frame=True)
        df = data.frame.copy()
        df['target'] = data.target
        return df
    if name == 'California Housing (regression)':
        # using fetch_california_housing (sklearn) as a regression dataset
        data = datasets.fetch_california_housing(as_frame=True)
        df = data.frame.copy()
        df['target'] = data.target
        return df
    if name == 'Digits (classification)':
        data = datasets.load_digits(as_frame=True)
        df = data.frame.copy()
        df['target'] = data.target
        return df
    return pd.DataFrame()


def describe_df(df):
    desc = df.describe(include='all').T
    info_buf = io.StringIO()
    df.info(buf=info_buf)
    info = info_buf.getvalue()
    return desc, info


def get_numeric_df(df):
    return df.select_dtypes(include=[np.number]).copy()


def apply_pca(X, n_components):
    pca = PCA(n_components=n_components)
    Xr = pca.fit_transform(X)
    return Xr, pca


def plotly_pca_scatter(Xr, labels=None, title='PCA Scatter', hover_text=None):
    # Xr shape: (n_samples, 2) or (n_samples, 3)
    if Xr.shape[1] == 2:
        fig = px.scatter(x=Xr[:, 0], y=Xr[:, 1], color=labels.astype(str) if labels is not None else None,
                         labels={'x': 'PC1', 'y': 'PC2'}, title=title, hover_name=hover_text)
    else:
        fig = px.scatter_3d(x=Xr[:, 0], y=Xr[:, 1], z=Xr[:, 2], color=labels.astype(str) if labels is not None else None,
                            labels={'x': 'PC1', 'y': 'PC2', 'z': 'PC3'}, title=title, hover_name=hover_text)
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    return fig


def plotly_3d_regression_plane(X, y, model=None, pca=None, title='3D Regression Fit'):
    # X: either original numeric features or already reduced 2D features
    # If X has >2 features and pca is None, will PCA to 2D for fitting & plotting
    if X.shape[1] != 2:
        pca_local = PCA(n_components=2)
        X2 = pca_local.fit_transform(X)
        used_pca = pca_local
    else:
        X2 = X
        used_pca = pca

    reg = model if model is not None else LinearRegression()
    reg.fit(X2, y)

    # create grid for surface
    x1_lin = np.linspace(X2[:, 0].min(), X2[:, 0].max(), 50)
    x2_lin = np.linspace(X2[:, 1].min(), X2[:, 1].max(), 50)
    xx1, xx2 = np.meshgrid(x1_lin, x2_lin)
    grid = np.c_[xx1.ravel(), xx2.ravel()]
    zz = reg.predict(grid).reshape(xx1.shape)

    # scatter points (3D) where z is y
    scatter = go.Scatter3d(x=X2[:, 0], y=X2[:, 1], z=y, mode='markers', marker=dict(size=4), name='Data')

    # surface
    surface = go.Surface(x=xx1, y=xx2, z=zz, opacity=0.6, name='Best-fit plane')

    layout = go.Layout(scene=dict(xaxis_title='X1', yaxis_title='X2', zaxis_title='Target'), title=title,
                       margin=dict(l=0, r=0, t=40, b=0))
    fig = go.Figure(data=[scatter, surface], layout=layout)
    return fig, reg, used_pca


def plotly_classifier_surface(X, y, clf, pca=None, title='Classifier Decision Surface'):
    # We'll reduce X to 2D via PCA if more than 2 dims
    if X.shape[1] != 2:
        pca_local = PCA(n_components=2)
        X2 = pca_local.fit_transform(X)
        used_pca = pca_local
    else:
        X2 = X
        used_pca = pca

    # mesh grid
    x_min, x_max = X2[:, 0].min() - 1, X2[:, 0].max() + 1
    y_min, y_max = X2[:, 1].min() - 1, X2[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]

    # If classifier was trained on original X, we need to inverse transform grid to original space
    try:
        inv_grid = used_pca.inverse_transform(grid) if used_pca is not None else grid
    except Exception:
        inv_grid = grid

    # Predict labels (numeric) for the grid
    try:
        preds = clf.predict(inv_grid)
    except Exception:
        # If classifier expects 2D already
        preds = clf.predict(grid)
    zz = preds.reshape(xx.shape).astype(float)

    # For a nicer 3D surface, we can make z be predicted class (numeric). Points colored by true label in scatter
    surface = go.Surface(x=xx, y=yy, z=zz, colorscale='Viridis', opacity=0.5, showscale=False, name='Decision surface')

    # scatter of data points in the 3D PCA space (use a third axis = 0 for visualization depth)
    scatter = go.Scatter3d(x=X2[:, 0], y=X2[:, 1], z=np.zeros(X2.shape[0]), mode='markers',
                           marker=dict(size=4, color=y.astype(int), colorscale='Viridis'), name='Data')

    layout = go.Layout(scene=dict(xaxis_title='PC1', yaxis_title='PC2', zaxis_title='Class (surface)'), title=title,
                       margin=dict(l=0, r=0, t=40, b=0))
    fig = go.Figure(data=[surface, scatter], layout=layout)
    return fig


# ----------------------- UI -----------------------
st.sidebar.title('Configuration')
mode = st.sidebar.selectbox('Mode', ['Supervised', 'Unsupervised'])

# datasets
supervised_datasets = {
    'Regression': ['Diabetes (regression)', 'California Housing (regression)'],
    'Classification': ['Iris (classification)', 'Wine (classification)', 'Digits (classification)']
}
unsupervised_datasets = ['Iris (classification)', 'Digits (classification)']

# Visualization controls
st.sidebar.subheader('Visualization')
apply_pca_opt = st.sidebar.selectbox('Apply PCA for visualization', ['None', 'PCA 2D', 'PCA 3D'], index=2)
use_plotly = st.sidebar.radio('Visualization engine', ['Plotly (interactive)'], index=0)

# Model selection
if mode == 'Supervised':
    sup_algo = st.sidebar.selectbox('Choose supervised algorithm', ['Linear Regression', 'Logistic Regression', 'SVM (Classification)', 'RandomForest (Classification)'])
    if 'Regression' in sup_algo or 'Linear' in sup_algo:
        ds_choice = st.sidebar.selectbox('Dataset', supervised_datasets['Regression'])
    else:
        ds_choice = st.sidebar.selectbox('Dataset', supervised_datasets['Classification'])
else:
    unsup_algo = st.sidebar.selectbox('Choose unsupervised algorithm', ['KMeans', 'Agglomerative', 'DBSCAN'])
    ds_choice = st.sidebar.selectbox('Dataset', unsupervised_datasets)
    if unsup_algo == 'KMeans':
        k = st.sidebar.slider('Select k (clusters)', 2, 12, 3)
    else:
        k = None

# Dataset upload
uploaded = st.sidebar.file_uploader('Upload CSV (optional)', type=['csv'])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.sidebar.success('Uploaded dataset loaded')
    except Exception as e:
        st.sidebar.error(f'Failed to load CSV: {e}')
        st.stop()
else:
    df = load_dataset(ds_choice)

if df is None or df.empty:
    st.error('No dataset loaded. Upload a CSV or pick one from the sidebar.')
    st.stop()

# Preprocessing
st.sidebar.subheader('Preprocessing')
label_col = None
if mode == 'Supervised':
    label_col = st.sidebar.selectbox('Select label/target column', options=list(df.columns), index=len(df.columns)-1 if 'target' in df.columns else 0)

# feature selection
all_cols = df.columns.tolist()
feature_cols = st.sidebar.multiselect('Select features (empty = all numeric except target)', options=all_cols)
if not feature_cols:
    numeric_cols = get_numeric_df(df).columns.tolist()
    if mode == 'Supervised' and label_col in numeric_cols:
        numeric_cols = [c for c in numeric_cols if c != label_col]
    feature_cols = numeric_cols

# scaling
scale_data = st.sidebar.checkbox('Standard scale features', value=True)

# prepare X, y
X_df = df[feature_cols].select_dtypes(include=[np.number]).copy()
if X_df.shape[1] == 0:
    st.error('No numeric features selected. Please choose numeric columns.')
    st.stop()
X = X_df.values
if mode == 'Supervised':
    y = df[label_col].values
else:
    y = None

if scale_data:
    try:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    except Exception:
        pass

# PCA for visualization (but not mandatory for modeling unless we choose so)
if apply_pca_opt == 'PCA 2D':
    X_viz, pca_viz = apply_pca(X, 2)
elif apply_pca_opt == 'PCA 3D':
    # if only 2 features exist PCA 3D will fail; handle
    n_comp = 3 if X.shape[1] >= 3 else 2
    X_viz, pca_viz = apply_pca(X, n_comp)
else:
    X_viz = X if X.shape[1] in [2, 3] else X[:, :3] if X.shape[1] >= 3 else X
    pca_viz = None

# Tabs
tabs = st.tabs(['Dataset Overview', 'Visualizations', 'Model Training', 'Evaluation'])

# ------- Dataset Overview -------
with tabs[0]:
    st.header('Dataset Overview')
    st.subheader('Preview')
    st.dataframe(df.head(200))

    st.subheader('Description & Info')
    desc, info = describe_df(df)
    st.write(desc)
    st.text(info)

    st.subheader('Correlation Heatmap (numeric features)')
    try:
        corr = X_df.corr()
        fig_corr = px.imshow(corr, text_auto='.2f', title='Correlation Heatmap')
        st.plotly_chart(fig_corr, use_container_width=True)
    except Exception as e:
        st.error(f'Correlation heatmap failed: {e}')

# ------- Visualizations -------
with tabs[1]:
    st.header('Visualizations')
    st.write('PCA projection used for visualization:' , apply_pca_opt)

    # PCA scatter
    try:
        if X_viz.shape[1] == 2:
            fig = plotly_pca_scatter(X_viz, labels=y if y is not None else None, title='2D Scatter (visualization)')
            st.plotly_chart(fig, use_container_width=True)
        elif X_viz.shape[1] == 3:
            fig = plotly_pca_scatter(X_viz, labels=y if y is not None else None, title='3D Scatter (visualization)')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info('Visualization: dataset has less than 2 dimensions; scatter not shown.')
    except Exception as e:
        st.error(f'PCA scatter failed: {e}')

    # Algorithm-specific visuals
    if mode == 'Supervised':
        st.subheader('Supervised Visuals')
        if 'Linear' in sup_algo:
            st.markdown('### 3D Regression Best-Fit Plane (interactive)')
            try:
                fig_plane, reg_model, used_pca = plotly_3d_regression_plane(X, y, model=None, pca=None, title='Interactive 3D Regression Fit')
                st.plotly_chart(fig_plane, use_container_width=True)
            except Exception as e:
                st.error(f'3D regression plane failed: {e}')
        else:
            st.markdown('### Classifier Decision Surface (approx, PCA reduced)')
            try:
                # train quick classifier for visualization
                clf = None
                if 'Logistic' in sup_algo:
                    clf = LogisticRegression(max_iter=2000)
                elif 'SVM' in sup_algo:
                    clf = SVC(probability=False)
                else:
                    clf = RandomForestClassifier()
                clf.fit(X, y)
                fig_cls = plotly_classifier_surface(X, y, clf, pca=None, title=f'{sup_algo} Decision Surface (PCA reduced)')
                st.plotly_chart(fig_cls, use_container_width=True)
            except Exception as e:
                st.error(f'Classifier decision surface failed: {e}')

    else:
        st.subheader('Unsupervised Visuals')
        try:
            # --- Elbow method for KMeans (added) ---
            if unsup_algo == 'KMeans':
                try:
                    n_samples = X.shape[0]
                    # choose sensible upper bound: min(12, n_samples-1) but at least 2
                    max_k = min(12, max(2, n_samples - 1))
                    if max_k >= 2:
                        ks = list(range(1, max_k + 1))
                        inertias = []
                        sil_scores = []
                        for kk in ks:
                            # KMeans requires n_clusters <= n_samples
                            if kk <= 0 or kk > n_samples:
                                inertias.append(np.nan)
                                sil_scores.append(np.nan)
                                continue
                            # skip computation for kk==1 for silhouette (undefined)
                            try:
                                km = KMeans(n_clusters=kk, random_state=42, n_init='auto')
                            except TypeError:
                                km = KMeans(n_clusters=kk, random_state=42)
                            km.fit(X)
                            inertias.append(km.inertia_)
                            if kk >= 2:
                                try:
                                    sil = silhouette_score(X, km.labels_)
                                    sil_scores.append(sil)
                                except Exception:
                                    sil_scores.append(np.nan)
                            else:
                                sil_scores.append(np.nan)

                        # plot inertia vs k (elbow)
                        try:
                            fig_elbow = px.line(x=ks, y=inertias, markers=True, title='Elbow Method: inertia vs k',
                                                labels={'x': 'k (clusters)', 'y': 'Inertia'})
                            fig_elbow.update_layout(xaxis=dict(dtick=1))
                            st.plotly_chart(fig_elbow, use_container_width=True)
                        except Exception:
                            st.info('Could not render elbow plot.')

                        # also show silhouette scores where valid
                        try:
                            fig_sil = px.line(x=ks, y=sil_scores, markers=True, title='Silhouette Score vs k',
                                              labels={'x': 'k (clusters)', 'y': 'Silhouette Score'})
                            fig_sil.update_layout(xaxis=dict(dtick=1))
                            st.plotly_chart(fig_sil, use_container_width=True)
                        except Exception:
                            pass
                    else:
                        st.info('Not enough samples to compute elbow method for KMeans.')
                except Exception as e:
                    st.info(f'Elbow computation failed: {e}')
            # --- end elbow method ---

            if unsup_algo == 'KMeans':
                model = KMeans(n_clusters=k, random_state=42)
                labels = model.fit_predict(X)
            elif unsup_algo == 'Agglomerative':
                model = AgglomerativeClustering(n_clusters=3)
                labels = model.fit_predict(X)
            else:
                model = DBSCAN()
                labels = model.fit_predict(X)

            # show PCA 3D with cluster colors if possible
            if X_viz.shape[1] == 3:
                fig = plotly_pca_scatter(X_viz, labels=labels, title=f'3D Clusters ({unsup_algo})')
                st.plotly_chart(fig, use_container_width=True)
            elif X_viz.shape[1] == 2:
                fig = plotly_pca_scatter(X_viz, labels=labels, title=f'2D Clusters ({unsup_algo})')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.write('Cluster labels:')
                st.write(pd.Series(labels).value_counts())

            if len(set(labels)) > 1:
                st.write('Silhouette score:', silhouette_score(X, labels))
        except Exception as e:
            st.error(f'Unsupervised viz failed: {e}')

# ------- Model Training -------
with tabs[2]:
    st.header('Model Training')
    test_size = st.slider('Test size (fraction)', 0.05, 0.5, 0.2)

    if mode == 'Supervised':
        if st.button('Train supervised model'):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
            if 'Linear' in sup_algo:
                model = LinearRegression()
                model.fit(X_train if X_train.shape[1]==2 else X_train[:, :2], y_train)  # simple: use first 2 features if >2
                # Evaluate
                y_pred = model.predict(X_test if X_test.shape[1]==2 else X_test[:, :2])
                st.write('R2:', r2_score(y_test, y_pred))
                st.write('MSE:', mean_squared_error(y_test, y_pred))
                try:
                    fig_plane, _, _ = plotly_3d_regression_plane(np.vstack((X_train, X_test)), np.hstack((y_train, y_test)), model=model)
                    st.plotly_chart(fig_plane, use_container_width=True)
                except Exception:
                    st.info('Could not plot regression plane interactively.')
            else:
                if 'Logistic' in sup_algo:
                    model = LogisticRegression(max_iter=2000)
                elif 'SVM' in sup_algo:
                    model = SVC()
                else:
                    model = RandomForestClassifier()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                st.write('Accuracy:', accuracy_score(y_test, y_pred))
                st.text(classification_report(y_test, y_pred))
                cm = confusion_matrix(y_test, y_pred)
                fig_cm = px.imshow(cm, text_auto=True, title='Confusion Matrix')
                st.plotly_chart(fig_cm, use_container_width=True)

    else:
        if st.button('Run clustering (train)'):
            if unsup_algo == 'KMeans':
                model = KMeans(n_clusters=k, random_state=42)
                labels = model.fit_predict(X)
                st.write('Cluster counts:')
                st.write(pd.Series(labels).value_counts())

                # Show elbow inside training run as well (helpful to pick k)
                try:
                    n_samples = X.shape[0]
                    max_k = min(12, max(2, n_samples - 1))
                    if max_k >= 2:
                        ks = list(range(1, max_k + 1))
                        inertias = []
                        for kk in ks:
                            try:
                                km = KMeans(n_clusters=kk, random_state=42, n_init='auto')
                            except TypeError:
                                km = KMeans(n_clusters=kk, random_state=42)
                            km.fit(X)
                            inertias.append(km.inertia_)
                        fig_elbow_train = px.line(x=ks, y=inertias, markers=True, title=f'Elbow (training) for dataset: inertia vs k',
                                                  labels={'x': 'k (clusters)', 'y': 'Inertia'})
                        fig_elbow_train.update_layout(xaxis=dict(dtick=1))
                        st.plotly_chart(fig_elbow_train, use_container_width=True)
                    else:
                        st.info('Not enough samples to compute elbow method for KMeans.')
                except Exception:
                    st.info('Could not compute elbow during training run.')

                if X_viz.shape[1] >= 2:
                    fig = plotly_pca_scatter(X_viz, labels=labels, title=f'KMeans (k={k}) clusters')
                    st.plotly_chart(fig, use_container_width=True)
            elif unsup_algo == 'Agglomerative':
                model = AgglomerativeClustering(n_clusters=3)
                labels = model.fit_predict(X)
                st.write(pd.Series(labels).value_counts())
            else:
                model = DBSCAN()
                labels = model.fit_predict(X)
                st.write(pd.Series(labels).value_counts())
            try:
                if len(set(labels)) > 1:
                    st.write('Silhouette score:', silhouette_score(X, labels))
            except Exception:
                st.info('Silhouette score could not be computed.')

# ------- Evaluation -------
with tabs[3]:
    st.header('Evaluation & Metrics')
    if mode == 'Supervised':
        st.markdown('Quick evaluation with a train/test split (no hyperparameter tuning)')
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            if 'Linear' in sup_algo:
                model = LinearRegression().fit(X_train if X_train.shape[1]==2 else X_train[:, :2], y_train)
                y_pred = model.predict(X_test if X_test.shape[1]==2 else X_test[:, :2])
                st.write('R2:', r2_score(y_test, y_pred))
                st.write('MSE:', mean_squared_error(y_test, y_pred))
            else:
                if 'Logistic' in sup_algo:
                    model = LogisticRegression(max_iter=2000)
                elif 'SVM' in sup_algo:
                    model = SVC()
                else:
                    model = RandomForestClassifier()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                st.write('Accuracy:', accuracy_score(y_test, y_pred))
                st.text(classification_report(y_test, y_pred))
        except Exception as e:
            st.error(f'Evaluation failed: {e}')
    else:
        st.markdown('Unsupervised evaluation: silhouette score and cluster counts when applicable')
        try:
            if unsup_algo == 'KMeans':
                model = KMeans(n_clusters=k, random_state=42).fit(X)
                labels = model.labels_
                if len(set(labels)) > 1:
                    st.write('Silhouette:', silhouette_score(X, labels))
                st.write(pd.Series(labels).value_counts())
            elif unsup_algo == 'Agglomerative':
                model = AgglomerativeClustering(n_clusters=3).fit(X)
                labels = model.fit_predict(X)
                if len(set(labels)) > 1:
                    st.write('Silhouette:', silhouette_score(X, labels))
                st.write(pd.Series(labels).value_counts())
            else:
                model = DBSCAN().fit(X)
                labels = model.labels_
                st.write(pd.Series(labels).value_counts())
                if len(set(labels)) > 1:
                    st.write('Silhouette:', silhouette_score(X, labels))
        except Exception as e:
            st.error(f'Unsupervised evaluation failed: {e}')

st.sidebar.markdown('---')
st.sidebar.markdown('Tips: For best interactive 3D plane visuals, use two numeric features or select PCA 2D/3D in the sidebar. Large datasets will take longer to render — consider downsampling for visualization.')

# EOF
