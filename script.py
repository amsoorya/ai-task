import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
import gensim
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel
from gensim.utils import simple_preprocess
import nltk
from nltk.corpus import stopwords
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Topic Modeling Dashboard",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def download_nltk_data():
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
    except:
        pass

download_nltk_data()

if 'lda_model' not in st.session_state:
    st.session_state.lda_model = None
if 'corpus' not in st.session_state:
    st.session_state.corpus = None
if 'dictionary' not in st.session_state:
    st.session_state.dictionary = None
if 'processed_docs' not in st.session_state:
    st.session_state.processed_docs = None

@st.cache_data
def load_20newsgroups(categories=None, num_samples=500):
    newsgroups = fetch_20newsgroups(
        subset='train',
        categories=categories,
        remove=('headers', 'footers', 'quotes'),
        random_state=42
    )
    docs = newsgroups.data[:num_samples]
    return docs

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    text = ' '.join(text.split())
    return text

def preprocess_documents(documents, min_word_length=3, max_word_length=15):
    stop_words = set(stopwords.words('english'))
    stop_words.update(['would', 'could', 'should', 'also', 'may', 'use', 'make'])
    
    processed_docs = []
    for doc in documents:
        cleaned = clean_text(doc)
        tokens = simple_preprocess(cleaned, deacc=True)
        tokens = [
            token for token in tokens 
            if token not in stop_words 
            and len(token) >= min_word_length 
            and len(token) <= max_word_length
        ]
        processed_docs.append(tokens)
    
    return processed_docs

def train_lda_model(processed_docs, num_topics=5, passes=10, iterations=100, random_state=42):
    dictionary = corpora.Dictionary(processed_docs)
    dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=1000)
    corpus = [dictionary.doc2bow(doc) for doc in processed_docs]
    
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=random_state,
        passes=passes,
        iterations=iterations,
        alpha='auto',
        per_word_topics=True
    )
    
    return lda_model, corpus, dictionary

def compute_coherence_score(lda_model, processed_docs, dictionary):
    coherence_model = CoherenceModel(
        model=lda_model,
        texts=processed_docs,
        dictionary=dictionary,
        coherence='c_v'
    )
    return coherence_model.get_coherence()

st.title("📊 Topic Modeling Dashboard")
st.markdown("Explore topics in text corpus using Latent Dirichlet Allocation (LDA)")

st.sidebar.header("⚙️ Configuration")

st.sidebar.subheader("1. Data Selection")
data_source = st.sidebar.radio(
    "Choose data source:",
    ["20 Newsgroups Dataset", "Upload Custom Text"]
)

documents = []

if data_source == "20 Newsgroups Dataset":
    categories = st.sidebar.multiselect(
        "Select categories:",
        ['comp.graphics', 'sci.med', 'rec.sport.baseball', 'talk.politics.guns', 'sci.space'],
        default=['comp.graphics', 'sci.med', 'sci.space']
    )
    num_samples = st.sidebar.slider("Number of documents:", 100, 1000, 500, 50)
    
    if st.sidebar.button("Load Dataset"):
        with st.spinner("Loading 20 Newsgroups dataset..."):
            documents = load_20newsgroups(categories, num_samples)
            st.session_state.raw_documents = documents
            st.sidebar.success(f"✅ Loaded {len(documents)} documents")
else:
    uploaded_file = st.sidebar.file_uploader("Upload text file (.txt)", type=['txt'])
    if uploaded_file:
        documents = uploaded_file.read().decode('utf-8').split('\n\n')
        st.session_state.raw_documents = documents
        st.sidebar.success(f"✅ Loaded {len(documents)} documents")

st.sidebar.subheader("2. Model Parameters")
num_topics = st.sidebar.slider("Number of topics:", 2, 20, 5, 1)
num_passes = st.sidebar.slider("Training passes:", 5, 50, 10, 5)
num_iterations = st.sidebar.slider("Iterations per pass:", 50, 500, 100, 50)
num_words_per_topic = st.sidebar.slider("Words per topic:", 5, 20, 10, 1)

if st.sidebar.button("🚀 Train Model", type="primary"):
    if 'raw_documents' not in st.session_state or not st.session_state.raw_documents:
        st.sidebar.error("Please load data first!")
    else:
        with st.spinner("Processing documents and training LDA model..."):
            processed_docs = preprocess_documents(st.session_state.raw_documents)
            st.session_state.processed_docs = processed_docs
            
            lda_model, corpus, dictionary = train_lda_model(
                processed_docs, 
                num_topics=num_topics,
                passes=num_passes,
                iterations=num_iterations
            )
            
            st.session_state.lda_model = lda_model
            st.session_state.corpus = corpus
            st.session_state.dictionary = dictionary
            
            coherence = compute_coherence_score(lda_model, processed_docs, dictionary)
            st.session_state.coherence = coherence
            
        st.sidebar.success("✅ Model trained successfully!")

if st.session_state.lda_model is not None:
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🔍 Topics", "📊 Visualization", "📄 Documents"])
    
    with tab1:
        st.header("Model Overview")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Number of Topics", num_topics)
        with col2:
            st.metric("Coherence Score", f"{st.session_state.coherence:.4f}")
        with col3:
            st.metric("Documents", len(st.session_state.raw_documents))
        
        st.subheader("Topic Distribution")
        
        topic_proportions = np.zeros(num_topics)
        for doc_bow in st.session_state.corpus:
            doc_topics = st.session_state.lda_model.get_document_topics(doc_bow)
            for topic_id, prob in doc_topics:
                topic_proportions[topic_id] += prob
        
        topic_proportions = topic_proportions / topic_proportions.sum()
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(range(num_topics), topic_proportions, color='steelblue')
        ax.set_xlabel('Topic ID')
        ax.set_ylabel('Proportion')
        ax.set_title('Topic Distribution Across Corpus')
        ax.set_xticks(range(num_topics))
        st.pyplot(fig)
    
    with tab2:
        st.header("Topic Details")
        
        for topic_id in range(num_topics):
            with st.expander(f"📌 Topic {topic_id}", expanded=(topic_id == 0)):
                top_words = st.session_state.lda_model.show_topic(topic_id, num_words_per_topic)
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    df_words = pd.DataFrame(top_words, columns=['Word', 'Weight'])
                    df_words['Weight'] = df_words['Weight'].round(4)
                    st.dataframe(df_words, use_container_width=True)
                
                with col2:
                    word_freq = {word: weight for word, weight in top_words}
                    wordcloud = WordCloud(
                        width=400, 
                        height=300, 
                        background_color='white'
                    ).generate_from_frequencies(word_freq)
                    
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
    
    with tab3:
        st.header("Interactive Visualization")
        st.info("💡 PyLDAvis visualization shows topic relationships and word distributions")
        
        try:
            vis_data = gensimvis.prepare(
                st.session_state.lda_model,
                st.session_state.corpus,
                st.session_state.dictionary,
                mds='mmds'
            )
            
            html_string = pyLDAvis.prepared_data_to_html(vis_data)
            st.components.v1.html(html_string, height=800, scrolling=True)
        except Exception as e:
            st.error(f"Error generating visualization: {str(e)}")
            st.info("Try adjusting model parameters or loading different data.")
    
    with tab4:
        st.header("Document Analysis")
        
        doc_index = st.selectbox(
            "Select document to analyze:",
            range(min(50, len(st.session_state.raw_documents))),
            format_func=lambda x: f"Document {x}"
        )
        
        if doc_index is not None:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Document Text")
                st.text_area(
                    "Content:",
                    st.session_state.raw_documents[doc_index],
                    height=200
                )
            
            with col2:
                st.subheader("Topic Distribution")
                
                doc_bow = st.session_state.corpus[doc_index]
                doc_topics = st.session_state.lda_model.get_document_topics(doc_bow)
                
                topic_dist = pd.DataFrame(doc_topics, columns=['Topic', 'Probability'])
                topic_dist = topic_dist.sort_values('Probability', ascending=False)
                topic_dist['Probability'] = topic_dist['Probability'].round(4)
                
                st.dataframe(topic_dist, use_container_width=True)
                
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.barh(topic_dist['Topic'].astype(str), topic_dist['Probability'], color='coral')
                ax.set_xlabel('Probability')
                ax.set_ylabel('Topic')
                ax.set_title('Topic Distribution')
                st.pyplot(fig)

else:
    st.info("👈 Configure parameters in the sidebar and click **Train Model** to begin")
    
    st.markdown("""
    ### How to use this dashboard:
    
    1. **Select Data Source**: Choose 20 Newsgroups dataset or upload your own text
    2. **Configure Parameters**: Adjust number of topics, training passes, and iterations
    3. **Train Model**: Click the train button to run LDA topic modeling
    4. **Explore Results**: View topics, coherence scores, and interactive visualizations
    
    ### About Topic Modeling:
    
    Latent Dirichlet Allocation (LDA) is an unsupervised machine learning technique that:
    - Discovers hidden topics in document collections
    - Represents each document as a mixture of topics
    - Represents each topic as a mixture of words
    
    **Coherence Score**: Measures topic quality (higher is better, typically 0.4-0.7)
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("**Topic Modeling Dashboard**")
st.sidebar.markdown("Built with Streamlit & Gensim")