import numpy as np
import pandas as pd
import gensim.downloader
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

model = gensim.downloader.load("word2vec-google-news-300")
EMBEDDING_DIM = 300

def document_vector(text):
    tokens = text.split()
    vectors = [model[t] for t in tokens if t in model]
    if len(vectors) == 0: return np.zeros(EMBEDDING_DIM, dtype=np.float32)
    return np.mean(vectors, axis=0)

def prepare_classification_data(file_path):
    df = pd.read_csv(file_path)

    x = np.zeros((len(df), EMBEDDING_DIM), dtype=np.float32)
    y = np.zeros(len(df), dtype=np.int64)

    reviews = df["review"].astype(str).tolist()
    sentiments = df["sentiment"].tolist()

    for i, review in enumerate(reviews):
        x[i] = document_vector(review)
        y[i] = 1 if sentiments[i] == "positive" else 0
    return x, y

class _SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, x):
        return self.net(x)

def train_classifier(X_train, y_train, hidden_dim=64, learning_rate=0.001, epochs=5, batch_size=32):
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    X_t = torch.tensor(np.asarray(X_train), dtype=torch.float32)
    y_t = torch.tensor(np.asarray(y_train), dtype=torch.long)

    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    clf = _SimpleMLP(EMBEDDING_DIM, hidden_dim, output_dim=2).to(device)
    optimizer = torch.optim.Adam(clf.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    clf.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = clf(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
    return clf

def evaluate_classifier(clf, X_test, y_test):
    clf.eval()
    with torch.no_grad():
        X_t = torch.tensor(np.asarray(X_test), dtype=torch.float32)
        logits = clf(X_t)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    y_true = np.asarray(y_test)

    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds),
        "recall": recall_score(y_true, preds),
        "f1": f1_score(y_true, preds),
    }
