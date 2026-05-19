from tokenizers import Tokenizer
import os, csv
from umLabeller.umLabeller import UniMorphLabeller
import matplotlib.pyplot as plt
import numpy as np
from pprint import pprint as pp
import string

tokenizerDir = "../tokenizers/"
corpusDir = "../corpusNoPunct/"
uml = UniMorphLabeller()

class Corpus():
    '''load in text corpus'''
    def __init__(self, corpusDir):
        self.fullTexts = [] # each file is a string in list, for tokenizing in batches
        self.wordCount = 0
        self.sizes = []
        self.splitTexts = [] # each file is a list of words, for aligning with tokens
        self.idx2Text = [] # keep track of the index from NSC of each text
        self.loadText(corpusDir)
    
    def loadText(self, corpusDir):
        # load all text in corpusDir for tokenizing
        try:
            for text in os.listdir(corpusDir):
                with open(corpusDir + text, "r") as f:
                    self.idx2Text.append(text.rstrip(".txt").lstrip("text_"))
                    content = f.read().lower()
                    split = content.split()
                    self.fullTexts.append(content)
                    self.splitTexts.append(split)
                    self.wordCount += len(split)
                    self.sizes.append(len(split))
        except:
            print("Directory doesn't exist")
        
    def getBatches(self):
        '''get the number of batches'''
        return len(self.fullTexts)

def analyze(tokenizerDir, corpusDir, uml, newFile):
    corpus = Corpus(corpusDir)

    # load all tokenizers in tokenizerDir
    tokenizers = []
    for file in os.listdir(tokenizerDir):
        tokenizer = Tokenizer.from_file(tokenizerDir + file)
        tokenizers.append(tokenizer)

    with open(newFile, "w") as csvFile:
        writer = csv.writer(csvFile)
        writer.writerow(["vocab_size", "token2Word_ratio", "number_of_word_split", "wordSplit2Word_ratio", "token_split_ratio", 'unsplit_count', "alien_count", "morph_count", "na_count", "morph_ratio", "morph_token_ratio"])

        for tokenizer in tokenizers:
            data = analyzeTokenizer(tokenizer, corpus, uml)
            writer.writerow(data)

def analyzeTokenizer(tokenizer, corpus, uml):
    data = [tokenizer.get_vocab_size()]
    fullTexts = corpus.fullTexts
    tokenBatches = tokenizer.encode_batch(fullTexts)

    tokenCount = 0
    splitWordCount = 0 # number of words that are split into subword tokens
    splitTokenCount = 0 # number of tokens that were split from words
    alienCount = 0
    morphCount = 0
    morphTokenCount = 0
    naCount = 0
    unsplitCount = 0
    
    for i in range(corpus.getBatches()):
        tokens = tokenBatches[i].tokens
        alignedTokens = alignToken(tokens)
        size = corpus.sizes[i]
        splitText = corpus.splitTexts[i]

        # make sure the tokens are aligned correctly
        assert(len(alignedTokens)==size)
        tokenCount += len(tokens)
        for j in range(len(alignedTokens)):
            token = alignedTokens[j]
            word = splitText[j]
    
            if len(token) > 1:
                splitTokenCount += len(token)
                splitWordCount += 1
                label = uml.auto_classify(word,token)
                if label == "alien":
                    alienCount += 1
                elif label == "morph":
                    morphCount += 1
                    morphTokenCount += len(token)
                else:
                    naCount +=1
            else:
                unsplitCount += 1
    
    data.append(tokenCount/corpus.wordCount)
    data.append(splitWordCount)
    data.append(splitWordCount/corpus.wordCount)
    data.append(splitTokenCount/tokenCount)
    data.append(unsplitCount)
    data.append(alienCount)
    data.append(morphCount)
    data.append(naCount)
    data.append(morphCount/splitWordCount)
    data.append(morphTokenCount/tokenCount)
    
    return data

def alignToken(tokens):
    '''using BPE word initial character to put tokens of one word into a list, 
    return a list of lists of tokens'''
    aligned = []
    bucket = []
    for i in range(len(tokens)):
        token = tokens[i]
        if token.startswith('Ġ'):
            aligned.append(bucket)
            bucket = [token]
        else:
            bucket.append(token)
    aligned.append(bucket)
    return aligned

def graphCSV(filename):
    res = dict()
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            res[int(row["vocab_size"])] = float(row["morph_count"])
    return res

if __name__ == "__main__":
    # analyze(tokenizerDir, corpusDir, uml, "../csv/tokenizer100M.csv")
    analyze(tokenizerDir, "../gecoCorpusNoPunct/", uml, "../csv/tokenizerGeco.csv")

