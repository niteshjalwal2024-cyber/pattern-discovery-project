import nbformat as nbf

nb = nbf.v4.new_notebook()

text_intro = """\
# Text Mining for Pattern Discovery in Unstructured Data

This notebook demonstrates **Pattern Discovery** techniques on unstructured text data. Unlike Information Extraction (which looks for specific entities), pattern discovery attempts to blindly find hidden structures, clusters, or themes without knowing what they are in advance.

We will use **Topic Modeling** via Latent Dirichlet Allocation (LDA).
"""

code_setup = """\
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Set matplotlib plots to appear inline
%matplotlib inline
"""

text_data = """\
## 1. Data Loading
We will use a subset of the "20 Newsgroups" dataset. To make it clear, we'll pick 4 very distinct topics: Space, Medicine, Electronics, and Religion. 
However, the algorithm *will not* know these labels. It has to discover the themes by itself.
"""

code_data = """\
categories = ['sci.space', 'sci.med', 'sci.electronics', 'soc.religion.christian']
dataset = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42)

print(f"Loaded {len(dataset.data)} unstructured text documents.")
print("\\nHere is a snippet of the first document:\\n")
print(dataset.data[0][:300], "...")
"""

text_prep = """\
## 2. Text Preprocessing
Machine learning algorithms only understand numbers. We use `CountVectorizer` to convert our text into a "Document-Term Matrix" where each column represents a word. We also remove common English "stop words" (like "the", "is", "at") because they don't contain structural meaning.
"""

code_prep = """\
# Initialize the Vectorizer
# max_df=0.95 means ignore words appearing in >95% of documents
# min_df=2 means ignore words appearing in <2 documents
vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')

# Transform our raw text into a matrix
tf_matrix = vectorizer.fit_transform(dataset.data)
print("Shape of our matrix: ", tf_matrix.shape)
"""

text_lda = """\
## 3. Pattern Discovery (Topic Modeling)
We now apply Latent Dirichlet Allocation (LDA). We will ask the algorithm to find 4 hidden topics.
"""

code_lda = """\
lda = LatentDirichletAllocation(n_components=4, max_iter=10, random_state=42)

# It learns the patterns
lda.fit(tf_matrix)
"""

text_analysis = """\
## 4. Analysis and Verification
Let's see the most important words that define each discovered topic. Ideally, the words should naturally describe Space, Medicine, Electronics, and Religion!
"""

code_analysis = """\
feature_names = vectorizer.get_feature_names_out()

def print_top_words(model, feature_names, n_top_words):
    for topic_idx, topic in enumerate(model.components_):
        message = f"Topic #{topic_idx + 1}: "
        # Get the top words for this topic
        message += ", ".join([feature_names[i]
                             for i in topic.argsort()[:-n_top_words - 1:-1]])
        print(message)
    print()

print_top_words(lda, feature_names, n_top_words=10)
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text_intro),
    nbf.v4.new_code_cell(code_setup),
    nbf.v4.new_markdown_cell(text_data),
    nbf.v4.new_code_cell(code_data),
    nbf.v4.new_markdown_cell(text_prep),
    nbf.v4.new_code_cell(code_prep),
    nbf.v4.new_markdown_cell(text_lda),
    nbf.v4.new_code_cell(code_lda),
    nbf.v4.new_markdown_cell(text_analysis),
    nbf.v4.new_code_cell(code_analysis)
]

with open('pattern_discovery.ipynb', 'w') as f:
    nbf.write(nb, f)
