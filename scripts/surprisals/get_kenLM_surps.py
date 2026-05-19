import kenlm, os, pprint, csv
from pprint import pprint as pp
from tokenizers import Tokenizer
from analyzeTokenizer import Corpus

tokList = [4257, 8257, 20257, 50257]

def analyze(corpus, tokenizer, model, filename):
    fullTexts = corpus.fullTexts
    print("start tokenizing")
    tokenBatches = tokenizer.encode_batch(fullTexts)
    print("end tokenizing")

    with open(filename, "w") as csvFile:
        writer = csv.writer(csvFile)
        writer.writerow(["text", "token", "context", "score"])
        for i in range(len(tokenBatches)):
            batch = tokenBatches[i]
            idx = corpus.idx2Text[i]
            tokens = batch.tokens
            scores = [(prob, length, oov) for (prob, length, oov) in model.full_scores(" ".join(tokens), bos=False, eos=False)]
            for j in range(len(scores)):
                data = [idx]
                data.append(tokens[j])
                context = ""
                for _ in range(1,scores[j][1]):
                    context = tokens[j-_] + " " + context 
                data.append(context)
                data.append(scores[j][0])
                writer.writerow(data)


def analyzeBySize(size):
    corpusDir = "../corpusAligned/"
    corpus = Corpus(corpusDir)
    model = kenlm.Model("./kenlmModel/train" + str(size) + ".binary")
    tokenizerFile = "tokenizer" + str(size) + ".json"
    tokenizer = Tokenizer.from_file(os.path.join("..", "diff_size_tokenizer_100M", tokenizerFile))
    filename = "../csv/" + str(size) + "kenlm.csv"
    print("Training kenlm model with vocab size", size, "and tokenizer", tokenizerFile, "saved at", filename)
    analyze(corpus, tokenizer, model, filename)

if __name__ == "__main__":
    for tok in tokList():
        analyzeBySize(tok)

