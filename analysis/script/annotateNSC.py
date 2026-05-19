import pandas as pd

tokList = [4257, 8257, 20257, 50257]

def annotate(newFolder, files, tokList):
    dfList = []

    for (i, _) in enumerate(tokList):
        df = pd.read_csv(files[i])
        df = df.pivot(columns = "index", index="text", values=["score", "score_corr", "label"])
        dfList.append(df)

    freq = pd.read_csv("./freq.tsv", delimiter="\t", header=None)
    freq["text"] = freq.apply(lambda row: int(row[0].split(".")[0]), axis=1)
    freq["index"] = freq.apply(lambda row: int(row[0].split(".")[1]), axis=1)
    freq["whole"] = freq.apply(lambda row: row[0].split(".")[2] == "whole", axis=1)
    freq = freq.filter(items=[1, 2, 3, "text", "index", "whole"])
    freq = freq.query("whole")
    freq = freq.pivot(columns = "index", index="text", values=3)

    print("begin merge...")
    nsc = pd.read_csv("../nsc/processed_RTs.tsv", delimiter="\t")
    for (i, df) in enumerate(dfList):
        print(i)
        nsc["score_{}".format(tokList[i])] = nsc.apply(lambda row: df["score"].loc[row.loc["item"], row.loc['zone']], axis=1)
        nsc["score_corr_{}".format(tokList[i])] = nsc.apply(lambda row: df["score_corr"].loc[row.loc["item"], row.loc['zone']], axis=1)
        nsc["label_{}".format(tokList[i])] = nsc.apply(lambda row: df["label"].loc[row.loc["item"], row.loc['zone']], axis=1)

    nsc["freq"] = nsc.apply(lambda row: freq.loc[row.loc["item"], row.loc['zone']], axis=1)

    nsc.to_csv(newFolder)

if __name__ == "__main__":
    # for kenlm
    files = []
    csvFolder = "./csv/kenlm/"
    newFolder = "./csv/NSCwithScoresKENLM.csv"
    for tok in tokList:
        files.append(csvFolder + "{}kenlmCombined.csv".format(tok))

    annotate(newFolder, files, tokList)


   # for lstm
   files = []
   csvFolder = "./csv/lstm/"
   newFolder = "./csv/NSCwithScoresLSTM.csv"
   for tok in tokList:
       files.append(csvFolder + "{}lstmCombined.csv".format(tok))
   print(files)

   annotate(newFolder, files, tokList)

   # for lstm
   files = []
   csvFolder = "./csv/gpt2/"
   newFolder = "./csv/NSCwithScoresGPT2.csv"
   for tok in tokList:
       files.append(csvFolder + "{}_gpt2Combined.csv".format(tok))
   print(files)

   annotate(newFolder, files, tokList)

   
