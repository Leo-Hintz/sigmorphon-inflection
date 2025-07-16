import pandas as pd

def preprocess(filepath):
    
    # load raw csv
    df = pd.read_csv(filepath, sep="\t", header=None)
    
    # give columns names
    df.columns = ['lemma', 'msd', 'label']
    
    processed = pd.DataFrame()
    
    # combine lemma and msd
    # remove special characters from msds
    df['msd'] = df['msd'].apply(lambda x: x.replace(';', '').replace('(', '').replace(')', ''))
    processed['input'] =  df['msd'] + '<MSD_SEP>' + df['lemma']
    
    processed['target'] = df['label']
    
    return processed.copy()
