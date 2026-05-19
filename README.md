# MorphTokenizer
 
## Downloaded files and installations
Create a virtual environment and activate, installing required dependencies in `requirements.txt`

Download `words.tsv`, `processed_RTs.tsv` and `all_stories.tok` from [Natural Stories Corpus](https://github.com/languageMIT/naturalstories)

Download `babylm_data` folder from [BabyLM Challenge](https://babylm.github.io/archive_2023.html)

To train kenlm models, install [kenlm](https://github.com/kpu/kenlm) into the `script` folder. There is a bug in this folder that can be fixed by adding the following line to line 16 in CMakeLists.txt 
```
set(CMAKE_CXX_STANDARD 11)
```

Otherwise, to use kenlm Python wrapper
```
pip3 install https://github.com/kpu/kenlm/archive/master.zip
```

## Scripts:
Run `babylmProcess.py` to reformat babylm into utf-8 encoding, which will be saved in `processedBabylm100M` folder. (This script has been modified to sentence-tokenized the corpus, putting each sentence on a newline for training kenlm models)

Run `corpusMerge.py` to combine `words.tsv` and` all_stories.tok` from Natural Stories Corpus into `corpusAligned` (punctuations are attached to preceding words) and `corpusNoPunct` (remove all punctiuations)

`retrainTokenizer.py` will generate the 100 tokenizers in `diff_size_tokenizer_100M`, with vocab size ranging from 257 to 50257, 500 step increment. `analyzeTokenizer.py` will generate the csv file with counts of tokens and labels.

Run `kenlmModel.py` to train 4 kenlm 5-gram models with vocab size 4257, 8257, 20257, 50257 and run `kenlmAnalyze.py` to generate csv files with 5-gram scores for each token. Then run `recombineTokens.py` to generate csv files where tokens are merged to correspond to each word. Finally, run `annotateNSCFixed.py` to add collumns to `processed_RTs.tsv` representing the different 5-gram scores from each model.

(lstm analysis is done on the server, look at README file there)

Results from the lstm models (saved on the server) have been scp to the `csv` folder. The `recombineTokens.py` and `annotateNSCFixed.py` scripts has an option to run the lstm csv, by merging the tokens into words and adding collumns to `processed_RTs.tsv` representing the different surprisal scores from each model. This annotated csv file is used by the Rmd files.

`recombineTokens.py` now has a pivoted option to reconfigure the csv file to having a separate row for each token in the tokenization. 