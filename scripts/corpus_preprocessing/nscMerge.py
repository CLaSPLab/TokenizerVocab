import csv

def wordsMerge(rootFolder, punct=True):
    fullTextDict = dict()

    with open("./nsc/words.tsv", "r", newline='') as file:
        tsv_file = csv.reader(file, delimiter="\t")
        for row in tsv_file:
            id = row[0].split(".")

            if punct:
                keyword = "whole"
            else:
                keyword = "word"
            
            if id[2] == keyword:
                if fullTextDict.get(id[0]) == None:
                    fullTextDict[id[0]] = []
                fullText = fullTextDict[id[0]]
                fullText.append(row[1])

    for key in fullTextDict:
        with open(rootFolder + key + ".txt", "w", newline="") as file:
            file.write(" ".join(fullTextDict[key]))  

def fullwordsMerge():
    fullTextDict = dict()

    with open("./nsc/all_stories.tok", "r", newline='') as file:
        tsv_file = csv.reader(file, delimiter="\t")
        for row in tsv_file:
            word = row[0]
            text = row[2]
            if fullTextDict.get(text) == None:
                fullTextDict[text] = []
            fullText = fullTextDict[text]
            fullText.append(word)

    del fullTextDict["item"]
    rootFolder = "./corpusAligned/text_"

    for key in fullTextDict:
        with open(rootFolder + key + ".txt", "w", newline="") as file:
            file.write(" ".join(fullTextDict[key])) 

if __name__ == "__main__":
    wordsMerge("./corpusNoPunct/text_", punct=False)
    fullwordsMerge()
    
