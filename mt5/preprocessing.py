import pandas as pd

def preprocess(filepath):
    
    # load raw csv
    df = pd.read_csv(filepath, sep="\t", header=None)
    
    # give columns names
    df.columns = ['lemma', 'msd', 'label']
    
    processed = pd.DataFrame()
    
    # combine lemma and msd
    processed['input'] =  df['msd'] + '<MSD_SEP>' + df['lemma']
    
    processed['target'] = df['label']
    
    return processed.copy()