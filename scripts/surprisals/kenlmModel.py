import os

from tokenizers import Tokenizer

trainDir = "../processedBabylm100M/"
tokList = [4257, 8257, 20257, 50257]

def preprocessTokenizeCorpus(trainDir, n):
    tokenizerFile = "../diff_size_tokenizer_100M/tokenizer" + str(n) + ".json"
    try:
        os.mkdir("kenlmModel")
        os.mkdir("kenlmModel/trainData")
    except:
        pass

    filename = "kenlmModel/trainData/kenLM_train_" + str(n) + ".txt"
    tokenizer = Tokenizer.from_file(tokenizerFile)
    fullText = []

    print("Start reading file...")

    for file in os.listdir(trainDir):
        with open(os.path.join(trainDir, file), "r") as f:
            text = f.read().lower()
            fullText.append(text)

    print("Start tokenizing...")

    tokens = "".join([" ".join(x.tokens) for x in tokenizer.encode_batch(fullText)]).replace('Ċ', '\n')

    print("Finished tokenizing")

    with open(filename, "w") as f:
        f.write(tokens)   

    print("Finished preprocessing")

if __name__ == "__main__":

    for tok in tokList:
        preprocessTokenizeCorpus(trainDir, tok)

        trainString = "./kenlm/build/bin/lmplz -o 5 < kenlmModel/trainData/kenLM_train_{}.txt > train{}.arpa".format(tok, tok)
        binString = "./kenlm/build/bin/build_binary train{}.arpa train{}.binary".format(tok, tok)

        print("\nStart building model\n\n")
        os.system("./kenlm/build/bin/lmplz -o 5 < kenlmModel/trainData/kenLM_train_50257.txt > train50257.arpa")
        print("\nFinish building model\n\n")
        
        print("\nStart binary\n\n")
        os.system("./kenlm/build/bin/build_binary train50257.arpa train50257.binary")
        print("\nFinish binary\n\n")