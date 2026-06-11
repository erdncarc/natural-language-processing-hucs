import math, random, re, codecs

class ngramLM:
    def __init__(self):
        self.numOfTokens = 0
        self.sizeOfVocab = 0
        self.numOfSentences = 0
        self.sentences = []
        self.uni = {}
        self.bi = {}
        self.tri = {}
        self.follow = {}

    def _tokenization(self, line):
        toks = re.findall(r"""(?x)
            (?:[A-ZÇĞIİÖŞÜ]\.)+
            | \d+(?:\.\d*)?(?:'\w+)?
            | \w+(?:-\w+)*(?:'\w+)?
            | \.\.\.
            | [][,;.?():_!#^+$%&><|/{}=\"'\\-]
        """, line)
        return [t.replace('I','ı').replace('İ','i').replace('Ç','ç').replace('Ğ','ğ').replace('Ö','ö').replace('Ş','ş').replace('Ü','ü').lower() for t in toks]

    def trainFromFile(self, fn):
        with codecs.open(fn, 'r', 'utf-8') as f:
            for line in f:
                tokens = self._tokenization(line)
                if not tokens: continue
                sentence = ['<s>']
                for token in tokens:
                    sentence.append(token)
                    if token in ('.','?','!'):
                        sentence.append('</s>')
                        self.sentences.append(sentence)
                        sentence = ['<s>']
                if len(sentence) > 1:
                    sentence.append('</s>')
                    self.sentences.append(sentence)
        self.numOfSentences = len(self.sentences)
        for sentence in self.sentences:
            for i, word in enumerate(sentence):
                self.uni[word] = self.uni.get(word, 0) + 1
                if i > 0:
                    b = (sentence[i - 1], word)
                    self.bi[b] = self.bi.get(b, 0) + 1
                    self.follow.setdefault(sentence[i - 1], {})[word] = self.follow.get(sentence[i - 1], {}).get(word, 0) + 1
                if i > 1:
                    t = (sentence[i-2], sentence[i - 1], word)
                    self.tri[t] = self.tri.get(t, 0) + 1
        self.numOfTokens = sum(self.uni.values())
        self.sizeOfVocab = len(self.uni)

    def vocab(self):
        return sorted(self.uni.items(), key=lambda x: (-x[1], x[0]))

    def bigrams(self):
        return sorted(self.bi.items(), key=lambda x: (-x[1], x[0]))

    def trigrams(self):
        return sorted(self.tri.items(), key=lambda x: (-x[1], x[0]))

    def unigramCount(self, w):
        return self.uni.get(w, 0)

    def bigramCount(self, b):
        return self.bi.get(b, 0)

    def trigramCount(self, t):
        return self.tri.get(t, 0)

    def unigramProb(self, w):
        c = self.uni.get(w, 0)
        return c / self.numOfTokens if c else 0

    def bigramProb(self, b):
        bc = self.bi.get(b, 0)
        uc = self.uni.get(b[0], 0)
        return bc / uc if bc and uc else 0

    def trigramProb(self, t):
        tc = self.tri.get(t, 0)
        bc = self.bi.get((t[0], t[1]), 0)
        return tc / bc if tc and bc else 0

    def unigramProb_SmoothingUNK(self, w):
        return (self.uni.get(w, 0) + 1) / (self.numOfTokens + self.sizeOfVocab + 1)

    def bigramProb_SmoothingUNK(self, b):
        uc = self.uni.get(b[0], 0)
        if uc == 0: return 1 / (self.sizeOfVocab + 1)
        return (self.bi.get(b, 0) + 1) / (uc + self.sizeOfVocab + 1)

    def trigramProb_SmoothingUNK(self, t):
        bc = self.bi.get((t[0], t[1]), 0)
        if bc == 0: return 1 / (self.sizeOfVocab + 1)
        return (self.tri.get(t, 0) + 1) / (bc + self.sizeOfVocab + 1)

    def sentenceProb(self, sent, model="bigram"):
        if not sent: return 0
        if model == "bigram":
            if len(sent) < 2: return self.unigramProb_SmoothingUNK(sent[0])
            p = 1.0
            for i in range(1, len(sent)): p *= self.bigramProb_SmoothingUNK((sent[i-1], sent[i]))
            return p
        elif model == "trigram":
            if len(sent) < 3: return self.sentenceProb(sent, "bigram")
            p = 1.0
            for i in range(2, len(sent)): p *= self.trigramProb_SmoothingUNK((sent[i-2], sent[i-1], sent[i]))
            return p
        else: #model="unigram"
            p = 1.0
            for w in sent: p *= self.unigramProb_SmoothingUNK(w)
            return p

    def perplexity(self, testFile, model="bigram"):
        sentences = []
        with codecs.open(testFile, 'r', 'utf-8') as f:
            for line in f:
                tokens = self._tokenization(line)
                if not tokens: continue
                sentence = ['<s>']
                for token in tokens:
                    sentence.append(token)
                    if token in ('.','?','!'):
                        sentence.append('</s>')
                        sentences.append(sentence)
                        sentence = ['<s>']
                if len(sentence) > 1:
                    sentence.append('</s>')
                    sentences.append(sentence)
        totalLog, N = 0.0, 0
        for sentence in sentences:
            if model == "bigram":
                for i in range(1, len(sentence)):
                    totalLog += math.log(self.bigramProb_SmoothingUNK((sentence[i-1], sentence[i])))
                    N += 1
            elif model == "trigram":
                for i in range(2, len(sentence)):
                    totalLog += math.log(self.trigramProb_SmoothingUNK((sentence[i-2], sentence[i-1], sentence[i])))
                    N += 1
            else: #model="unigram"
                for w in sentence:
                    totalLog += math.log(self.unigramProb_SmoothingUNK(w))
                    N += 1
        return math.exp(-totalLog / N) if N else 0

    def generateSentence(self, sent=["<s>"], maxFollowWords=3, maxWordsInSent=20):
        greedy = sent is None
        sent = list(sent) if sent else ["<s>"]
        words = 0
        while sent[-1] != '</s>' and words < maxWordsInSent:
            last = sent[-1]
            f = self.follow.get(last)
            if not f: break
            top = sorted(f.items(), key=lambda x: (-x[1], x[0]))[:maxFollowWords]
            if greedy: sent.append(top[0][0])
            else:
                ws, fs = zip(*top)
                sent.append(random.choices(ws, weights=fs, k=1)[0])
            words += 1
        if sent[-1] != '</s>': sent.append('</s>')
        return sent