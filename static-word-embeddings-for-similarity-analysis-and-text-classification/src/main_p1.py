import gensim.downloader
import numpy as np

model = gensim.downloader.load("word2vec-google-news-300")
EMBEDDING_DIM = model.vector_size

def replace_with_similar(sentence, indices):
    tokens = sentence.split()

    similar_dict = {}
    for idx in indices:
        word = tokens[idx]
        similar_dict[word] = model.most_similar(word, topn=5)

    new_tokens = list(tokens)
    for idx in indices:
        word = tokens[idx]
        new_tokens[idx] = similar_dict[word][0][0]
    new_sentence = " ".join(new_tokens)

    return new_sentence, similar_dict

def sentence_vector(sentence):
    tokens = sentence.split()

    vector_dict = {}
    for token in tokens:
        if token in model: vector_dict[token] = model[token]
        else: vector_dict[token] = np.zeros(EMBEDDING_DIM, dtype=np.float32)

    if len(tokens) == 0: sentence_vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    else:
        total = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for token in tokens: total = total + vector_dict[token]
        sentence_vec = total / len(tokens)

    return vector_dict, sentence_vec

def most_similar_sentences(file_path, query):
    with open(file_path, "r", encoding="utf-8") as f:
        sentences = [line.strip() for line in f if line.strip()]
    _, query_vec = sentence_vector(query)

    results = []
    for s in sentences:
        _, s_vec = sentence_vector(s)
        norm = np.linalg.norm(query_vec) * np.linalg.norm(s_vec)
        cos = float(np.dot(query_vec, s_vec) / norm) if norm != 0 else 0
        results.append((s, cos))

    results.sort(key=lambda x: x[1], reverse=True)
    return results

def analyze_dimension_contributions(word1, word2, top_k=10):
    u = model[word1]
    v = model[word2]

    contributions = []
    for i in range(len(u)):
        contrib_f32 = u[i] * v[i]
        contributions.append((i, float(contrib_f32), float(u[i]), float(v[i])))

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_k]
