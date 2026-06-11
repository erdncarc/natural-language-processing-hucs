import nltk
from nltk.corpus import brown
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
from collections import defaultdict, Counter

nltk.download('brown', quiet=True)
nltk.download('universal_tagset', quiet=True)

class HMMTagger:
    def __init__(self):
        self.transitions = defaultdict(Counter)
        self.emissions = defaultdict(Counter)
        self.tags = set()
        self.vocab = set()
        self.tag_counts = Counter()

    def train(self, tagged_sents):
        for tagged_sent in tagged_sents:
            previous = '<START>'
            for word, tag in tagged_sent:
                self.transitions[previous][tag] += 1
                self.emissions[tag][word] += 1
                self.tag_counts[tag] += 1
                self.tags.add(tag)
                self.vocab.add(word)
                previous = tag

    def get_emission_prob(self, word, tag):
        Ct, V = self.tag_counts[tag], len(self.vocab)
        if word not in self.vocab: p = 1.0 / (Ct + V)
        else: p = (self.emissions[tag][word] + 1e-10) / Ct
        return np.log(p)

    def get_transition_prob(self, prev_tag, curr_tag):
        T, C1, C2 = len(self.tags), sum(self.transitions[prev_tag].values()), self.transitions[prev_tag][curr_tag]
        return np.log((C2 + 1) / (C1 + T))

    def viterbi(self, sentence):
        tags_list = sorted(self.tags)
        m, n = len(tags_list), len(sentence)
        tag_to_idx = {tag: i for i, tag in enumerate(tags_list)}

        viterbiM = np.full((m, n), -np.inf)
        backpointer = np.zeros((m, n), dtype=int)

        for i, tag in enumerate(tags_list):
            transition = self.get_transition_prob('<START>', tag)
            emission = self.get_emission_prob(sentence[0], tag)
            viterbiM[i, 0] = transition + emission

        for i in range(1, n):
            for j, currentT in enumerate(tags_list):
                emission = self.get_emission_prob(sentence[i], currentT)
                scores = np.array([viterbiM[k, i - 1] + self.get_transition_prob(tags_list[k], currentT) for k in range(m)])
                scores += emission
                best = np.argmax(scores)
                viterbiM[j, i] = scores[best]
                backpointer[j, i] = best

        indices = [0] * n
        indices[n - 1] = np.argmax(viterbiM[:, n - 1])
        for i in range(n - 1, 0, -1): indices[i - 1] = backpointer[indices[i], i]
        return [tags_list[idx] for idx in indices]

def main():
    tagged_sents = list(brown.tagged_sents(tagset='universal'))
    
    print(f"Total sentences in dataset: {len(tagged_sents)}")
    print(f"\nFirst example sentence:\n{tagged_sents[0]}")
    
    universal_tags = sorted(set(tag for sent in tagged_sents for word, tag in sent))
    print(f"\nUniversal Tags: {universal_tags}")

    train_sents, test_sents = train_test_split(tagged_sents, test_size=0.2, random_state=42)
    
    print(f"\nWorking with Subset -> Train sentences: {len(train_sents)}, Test sentences: {len(test_sents)}")
    
    tagger = HMMTagger()
    tagger.train(train_sents)

    transitions_summary = {k: dict(sorted(v.items())[:5]) for k, v in sorted(tagger.transitions.items())[:5]}
    emissions_summary = {k: dict(sorted(v.items())[:5]) for k, v in sorted(tagger.emissions.items())[:5]}

    print(f"\nTagger Transitions (first 5 sorted): {transitions_summary}")
    print(f"\nTagger Emissions (first 5 sorted): {emissions_summary}")
    print(f"\nTagger Tags (sorted): {sorted(list(tagger.tags))}")
    print(f"\nVocabulary size: {len(tagger.vocab)}")
    print(f"\nTagger Vocab (first 5 sorted): {sorted(list(tagger.vocab))[:5]}")
    print(f"\nTagger Tag Counts (sorted items): {dict(sorted(tagger.tag_counts.items()))}")

    print("\n=== VITERBI DECODING & EVALUATION ===")
    y_true = []
    y_pred = []
    last_5_samples = []

    print("Starting decoding for test sentences...")
    for i, sent in enumerate(test_sents):
        words = [w for w, t in sent]
        true_tags = [t for w, t in sent]
        
        pred_tags = tagger.viterbi(words)
        
        y_true.extend(true_tags)
        y_pred.extend(pred_tags)
        
        if i >= len(test_sents) - 5:
            last_5_samples.append((words, true_tags, pred_tags))
        
        if (i + 1) % 2500 == 0:
            print(f"Processed {i+1}/{len(test_sents)} sentences...")

    print("\n=== FINAL RESULTS ===")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    print("=== SAMPLE PREDICTIONS (LAST 5 SENTENCES) ===")
    for words, true, pred in last_5_samples:
        print("-" * 50)
        print(f"SENTENCE  : {' '.join(words)}")
        print(f"ORIGINAL  : {true}")
        print(f"PREDICTED : {pred}")

if __name__ == "__main__":
    main()
