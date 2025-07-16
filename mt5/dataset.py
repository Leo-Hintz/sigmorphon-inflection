from torch.utils.data import Dataset
import pandas as pd
from preprocessing import preprocess

class SigmorphonInflectionDataset(Dataset):
    
    def __init__(self, filepath, tokenizer):
        
        #use speical token to seperate lemma and msd vectors
        #(vectorize msds to allow the model to learn the structure of this)
        df = preprocess(filepath)
        tokenizer.add_special_tokens({'additional_special_tokens': ['<MSD_SEP>']})
        
        # -- tokenize inputs and targets --
        self.model_inputs = tokenizer(
            list(df['input']),
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        
        self.targets = tokenizer(
            list(df['target']),
            padding=True,
            truncation=True,
            return_tensors='pt'
        )['input_ids']
        
        self.len = len(df)
        self.current_index = 0
        
    def __len__(self):
        return self.len
    
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.model_inputs.items()}
        item['labels'] = self.targets[idx]
        return item
