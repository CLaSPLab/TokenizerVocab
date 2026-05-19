import os, codecs 
from nltk.tokenize import sent_tokenize
from pathlib import Path

def process(rootDir, newDir):
    '''
    Fixes weird encoding problems in the babylm data
    '''
    newDir = Path(newDir)
    newDir.mkdir(parents=True, exist_ok=True)
    
    rootDir = Path(rootDir)
    
    for file in rootDir.iterdir():
        print(file)
        with codecs.open(file, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        print(newDir / file.parts[-1])
        with codecs.open(newDir / file.parts[-1], "w", encoding='utf-8') as _:
            _.write("\n".join(sent_tokenize(text)))

if __name__ == "__main__":
    process("./babylm_data/babylm_100M", "./processedBabylm100M/train/")
    process("./babylm_data/babylm_dev", "./processedBabylm100M/dev/")
    process("./babylm_data/babylm_test", "./processedBabylm100M/test/")
