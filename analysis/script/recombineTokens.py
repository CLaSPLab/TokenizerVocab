import csv
from umLabeller import UniMorphLabeller
from string import punctuation
from pprint import pprint
from pathlib import Path

tokList = [4257, 8257, 20257, 50257]
uml = UniMorphLabeller()

def recombineTokens(filename, newfile, folder, newFolder, lstm=False, pivoted=False):
    csvDict = []
    with open(Path("./csv/") / folder / filename, "r") as file:
        reader = csv.DictReader(file)
        currentWord = ""
        currentScore = 0
        currentText = ""
        currentIndex = 1 
        currentTokens = []
        currentCorr = 0
        for row in reader:
            if currentText == "":
                # for the first element in the table or the start of a sentence, 
                # get the id of the first text and intialize everything
                currentText = row["text"]
                currentWord += row["token"]
                currentScore += float(row["score"])
                currentTokens.append(row["token"])
                currentCorr = float(row["EOW_corr"])

            elif row["token"].startswith("Ġ"): 
                # if we find a word-initial token, 
                # we add the previous word to the dict, increment index and reset all other count 
                csvDict.append({"index":currentIndex, "text":currentText, "word":currentWord, "score":-currentScore, "tokens":currentTokens, "score_corr":-currentScore-currentCorr})
                currentWord = row["token"]
                currentScore = float(row["score"])
                currentIndex += 1
                currentTokens = [row["token"]]
                currentCorr = float(row["EOW_corr"])
            
            elif lstm and row["token"] == "Ċ":
                # for lstm files, if encounter sentence end token, 
                # skip it
                pass

            elif row["text"] != currentText:
                # if the text changes, 
                # we add the last word of previous text and reset all count, including word index
                csvDict.append({"index":currentIndex, "text":currentText, "word":currentWord, "score":-currentScore, "tokens":currentTokens, "score_corr":-currentScore-currentCorr})
                currentIndex = 1
                currentWord = row["token"]
                currentScore = float(row["score"])
                currentText = row["text"]
                currentTokens = [row["token"]]
                currentCorr = float(row["EOW_corr"])

            elif row["prev"] == "<s>":
                # if the sentence changes, we add the previous word to the dict, increment index and reset all other count
                # this is the same as finding word-intial token, just written out for clarity
                csvDict.append({"index":currentIndex, "text":currentText, "word":currentWord, "score":-currentScore, "tokens":currentTokens, "score_corr":-currentScore-currentCorr})
                currentWord = row["token"]
                currentScore = float(row["score"])
                currentIndex += 1
                currentTokens = [row["token"]]
                currentCorr = float(row["EOW_corr"])

            else:
                # otherwise, append the word and increment the score
                currentWord += row["token"]
                currentScore += float(row["score"])
                currentTokens.append(row["token"])
                currentCorr = float(row["EOW_corr"])

        csvDict.append({"index":currentIndex, "text":currentText, "word":currentWord, "score":-currentScore, "tokens":currentTokens, "score_corr":-currentScore-currentCorr})

    for item in csvDict:
        # Clean up words by removing <s> tokens and punct
        justWord = item["word"].lstrip("Ġ").strip(punctuation)

        tokens = item["tokens"]
        newTokens = item["tokens"].copy()
        newTokens[0] = newTokens[0].lstrip("Ġ") 

        # Get rid of punct at end and start of tokens
        r = len(newTokens) - 1
        while r >= 0:
            token = tokens[r]
            if token.strip(punctuation) != "":
                break
            else:
                newTokens.pop()
                r -= 1
        
        l = 0
        while l < len(tokens):
            token = tokens[l].lstrip("Ġ")
            if token.strip(punctuation) != "":
                break
            else:
                newTokens.pop(0)
                l += 1
                
        # Umlabelling
        item["justWord"] = justWord
        item["cleanTokens"] = newTokens
        item["label"] = uml.auto_classify(justWord, newTokens)

        #fix score for lstm
        if lstm:
            item["score"] = - item["score"]

    if pivoted:
        csvDict = pivotTokens(csvDict)
        with open("./csv/" + newFolder + newfile, "w") as file:
            fieldnames=["tokenId", "id", "word", "token", "label", "score", "score_corr"]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in csvDict:
                writer.writerow(row)
    else:
        with open("./csv/" + newFolder + newfile, "w") as file:
            fieldnames=["index", "text", "word", "score", "score_corr", "tokens", "justWord", "cleanTokens", "label"]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in csvDict:
                writer.writerow(row)

def pivotTokens(csvDict):
    res = []
    for item in csvDict:
        for i, token in enumerate(item["cleanTokens"]):
            pivotedDict = dict()
            pivotedDict["tokenId"] = "{}.{}.{}".format(item['text'], item["index"], i)
            pivotedDict["id"] = "{}.{}".format(item['text'], item["index"])
            pivotedDict["word"] = item["justWord"]
            pivotedDict["token"] = token
            pivotedDict["label"] = item["label"]
            pivotedDict["score"] = item["score"]
            pivotedDict["score_corr"] = item["score_corr"]
            res.append(pivotedDict)
    
    return res


if __name__ == "__main__":
     for tok in tokList:
         filename = "{}kenlm.csv".format(tok)
         newfile = "{}kenlmCombined.csv".format(tok)
         folder = "kenlm/"
         newFolder = "kenlm"
         recombineTokens(filename, newfile, folder, newFolder)

     for tok in tokList + [257]:
         filename = "{}lstm.csv".format(tok)
         newfile = "{}lstmCombined.csv".format(tok)
         folder = "lstm/"
         newFolder = "lstm/"
         recombineTokens(filename, newfile, folder, newFolder, lstm=True)

     for tok in tokList + [257]:
         filename = "{}lstm.csv".format(tok)
         newfile = "{}lstmCombined.csv".format(tok)
         folder = "geco/"
         newFolder = "gecoMerge/"
         recombineTokens(filename, newfile, folder, newFolder, lstm=True)
        
    for tok in tokList:
        filename = "{}_gpt2.csv".format(tok)
        newfile = "{}_gpt2Combined.csv".format(tok)
        folder = "gpt2_surps/"
        newFolder = "gpt2_surps/"
        recombineTokens(filename, newfile, folder, newFolder, lstm=True)

