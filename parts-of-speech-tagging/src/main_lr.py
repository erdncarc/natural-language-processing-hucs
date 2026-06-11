import nltk
from nltk.corpus import brown
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

nltk.download('brown', quiet=True)
nltk.download('universal_tagset', quiet=True)

def extract_features(sentence, index):
    word = sentence[index]
    features = {
        'word': word,
        'word.lower': word.lower(),

        'word.isupper': word.isupper(),
        'word.istitle': word.istitle(),
        'word.isdigit': word.isdigit(),
        'word.has_digit': any(c.isdigit() for c in word),
        'word.has_hyphen': '-' in word,
        'word.has_dot': '.' in word,

        'suffix1': word[-1:].lower(),
        'suffix2': word[-2:].lower(),
        'suffix3': word[-3:].lower(),
        'suffix4': word[-4:].lower(),

        'prefix1': word[:1].lower(),
        'prefix2': word[:2].lower(),
        'prefix3': word[:3].lower(),

        'word.length': len(word),
        'word.length_gt5': len(word) > 5,
        'word.length_gt10': len(word) > 10,

        'is_first': index == 0,
        'is_last': index == len(sentence) - 1,

        'prev_word': sentence[index - 1].lower() if index > 0 else '<START>',
        'prev_word.istitle': sentence[index - 1].istitle() if index > 0 else False,
        'prev_word.isupper': sentence[index - 1].isupper() if index > 0 else False,
        'prev_suffix2': sentence[index - 1][-2:].lower() if index > 0 else '<START>',
        'prev_suffix3': sentence[index - 1][-3:].lower() if index > 0 else '<START>',

        'prev2_word': sentence[index - 2].lower() if index > 1 else '<START2>',

        'next_word': sentence[index + 1].lower() if index < len(sentence) - 1 else '<END>',
        'next_word.istitle': sentence[index + 1].istitle() if index < len(sentence) - 1 else False,
        'next_word.isupper': sentence[index + 1].isupper() if index < len(sentence) - 1 else False,
        'next_suffix2': sentence[index + 1][-2:].lower() if index < len(sentence) - 1 else '<END>',
        'next_suffix3': sentence[index + 1][-3:].lower() if index < len(sentence) - 1 else '<END>',

        'next2_word': sentence[index + 2].lower() if index < len(sentence) - 2 else '<END2>',

        'prev_curr': (sentence[index - 1].lower() if index > 0 else '<START>') + '_' + word.lower(),
        'curr_next': word.lower() + '_' + (sentence[index + 1].lower() if index < len(sentence) - 1 else '<END>'),
    }
    return features

def main():
    tagged_sents = list(brown.tagged_sents(tagset='universal'))
    
    print(f"Total sentences in dataset: {len(tagged_sents)}")
    print(f"\nFirst example sentence:\n{tagged_sents[0]}")
    
    universal_tags = sorted(set(tag for sent in tagged_sents for word, tag in sent))
    print(f"\nUniversal Tags: {universal_tags}")

    train_sents, test_sents = train_test_split(tagged_sents, test_size=0.2, random_state=42)
    
    print(f"\nWorking with Subset -> Train sentences: {len(train_sents)}, Test sentences: {len(test_sents)}")

    X_train, y_train = [], []
    for train_sent in train_sents:
        words = [w for w, t in train_sent]
        for i, (word, tag) in enumerate(train_sent):
            X_train.append(extract_features(words, i))
            y_train.append(tag)

    X_test, y_test = [], []
    for test_sent in test_sents:
        words = [w for w, t in test_sent]
        for i, (word, tag) in enumerate(test_sent):
            X_test.append(extract_features(words, i))
            y_test.append(tag)

    model = Pipeline([
        ('vectorizer', DictVectorizer(sparse=True)),
        ('classifier', LogisticRegression(
            max_iter=950,
            C=1.0,
            solver='lbfgs'
        ))
    ])
    model.fit(X_train, y_train)

    print("\n=== LOGISTIC REGRESSION EVALUATION ===")
    y_pred = []
    last_5_samples = []

    print("Starting decoding for test sentences...")

    for i, sent in enumerate(test_sents):
        words = [w for w, t in sent]
        true_tags = [t for w, t in sent]
        
        # Extract features for the current sentence
        sent_features = [extract_features(words, i) for i in range(len(words))]
        pred_tags = model.predict(sent_features)
        pred_tags_list = [str(t) for t in pred_tags]
        
        y_pred.extend(pred_tags_list)
        
        if i >= len(test_sents) - 5:
            last_5_samples.append((words, true_tags, pred_tags_list))
        
        if (i + 1) % 2500 == 0:
            print(f"Processed {i+1}/{len(test_sents)} sentences...")

    print("\n=== FINAL RESULTS ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\n=== SAMPLE PREDICTIONS (LAST 5 SENTENCES) ===")
    for words, true, pred in last_5_samples:
        print("-" * 50)
        print(f"SENTENCE  : {' '.join(words)}")
        print(f"ORIGINAL  : {true}")
        print(f"PREDICTED : {pred}")

if __name__ == "__main__":
    main()
