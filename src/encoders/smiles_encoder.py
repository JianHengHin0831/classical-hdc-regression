import codecs
import random
from collections import Counter
import numpy as np

# Attempt to import SmilesPE tokenizers if available in environment
try:
    from SmilesPE.tokenizer import SPE_Tokenizer, atomwise_tokenizer
except ImportError:
    SPE_Tokenizer = None
    atomwise_tokenizer = None


# =====================================================================
# Original MoleHD Tokenization Functions (Direct Reproduction)
# =====================================================================

def data_tokenize_characterwise(X, num_tokens=1500):
    """
    Tokenizes the entire dataset using characterwise tokenization method.
    Direct implementation from original MoleHD codebase.
    """
    scopus = []
    for smile in X:
        scopus += list(smile)

    if len(set(scopus)) < num_tokens:
        num_tokens = len(set(scopus))
 
    token_counter = Counter(scopus).most_common(num_tokens)
    dict_map = {x[0]: i for i, x in enumerate(token_counter)}

    data_tokenized = []
    for sample in X:
        sample_token = list(sample)
        sample_token = [dict_map[x] if x in dict_map else num_tokens for x in sample_token]
        data_tokenized.append(sample_token)
        
    return data_tokenized


def data_tokenize_atomwise(X, num_tokens=1500):
    """
    Tokenizes the entire dataset using atomwise tokenization method.
    Direct implementation from original MoleHD codebase.
    """
    if atomwise_tokenizer is None:
        raise ImportError("SmilesPE is required for atomwise tokenization. Please install smilespe.")

    scopus = []
    for smile in X:
        toks = atomwise_tokenizer(smile)
        scopus += toks

    if len(set(scopus)) < num_tokens:
        num_tokens = len(set(scopus))

    token_counter = Counter(scopus).most_common(num_tokens)
    dict_map = {x[0]: i for i, x in enumerate(token_counter)}

    data_tokenized = []
    for sample in X:
        sample_token = atomwise_tokenizer(sample)
        sample_token = [dict_map[x] if x in dict_map else num_tokens for x in sample_token]
        data_tokenized.append(sample_token)
        
    return data_tokenized


def data_tokenize_smiles_pretrained(X, num_tokens=1500, vocab_path='./data/SPE_ChEMBL.txt'):
    """
    Tokenizes the entire dataset using pretrained SmilesPE model.
    Direct implementation from original MoleHD codebase.
    """
    if SPE_Tokenizer is None:
        raise ImportError("SmilesPE is required for smiles_pretrained tokenization. Please install smilespe.")

    spe_vob = codecs.open(vocab_path)
    spe = SPE_Tokenizer(spe_vob)

    scopus = [] 
    for sample in X:
        sample_token = spe.tokenize(sample).split(' ')
        scopus = scopus + sample_token
        
    token_counter = Counter(scopus).most_common(num_tokens)
    dict_map = {x[0]: i for i, x in enumerate(token_counter)}
        
    data_tokenized = []
    for sample in X:
        sample_token = spe.tokenize(sample).split(' ')
        sample_token = [dict_map[x] if x in dict_map else num_tokens for x in sample_token]
        data_tokenized.append(sample_token)
        
    return data_tokenized


# =====================================================================
# Original MoleHD Hypervector Construction (Direct Reproduction)
# =====================================================================

def create_data_HV(data_tokenized, gramsize=3, num_tokens=1500, dim=10000, max_pos=256, random_state=0):
    """
    Creates hypervectors from the tokenized molecules using n-gram encoding.
    Direct implementation from original MoleHD codebase.
    """
    random.seed(random_state)
    item_mem = np.random.choice((-1, 1), (num_tokens + 1, dim))

    data_HV = []
    for sample_ in data_tokenized:
        sample_ = sample_[:max_pos]
        sample_ = [item_mem[i] for i in sample_]

        sample_hv = np.ones_like(sample_[0])

        for token_idx in range(len(sample_) - gramsize + 1):
            if gramsize == 1:
                sample_hv = sample_hv + sample_[token_idx]
            elif gramsize == 2:
                sample_hv = sample_hv + np.multiply(sample_[token_idx], sample_[token_idx + 1])
            elif gramsize == 3:
                sample_hv = sample_hv + np.multiply(
                    sample_[token_idx], 
                    np.multiply(sample_[token_idx + 1], sample_[token_idx + 2])
                )
            elif gramsize == 4:
                sample_hv = sample_hv + np.multiply(
                    np.multiply(sample_[token_idx], np.multiply(sample_[token_idx + 1], sample_[token_idx + 2])), 
                    sample_[token_idx + 3]
                )

        sample_hv[sample_hv > max_pos] = max_pos
        sample_hv[sample_hv < -max_pos] = -max_pos
        data_HV.append(sample_hv)
        
    return np.array(data_HV, dtype=np.float64)


# =====================================================================
# Standard Wrapper Class for Experiment Pipeline
# =====================================================================

class MoleHDSMILESEncoder:
    """
    Encapsulates authentic MoleHD 1D SMILES encoding routines into a standardized class.
    """
    
    def __init__(self, dim=10000, gramsize=3, num_tokens=500, max_pos=256, 
                 encoding_scheme="characterwise", random_state=0):
        self.dim = int(dim)
        self.gramsize = int(gramsize)
        self.num_tokens = int(num_tokens)
        self.max_pos = int(max_pos)
        self.encoding_scheme = str(encoding_scheme).lower()
        self.random_state = int(random_state)
        
    def encode(self, smiles_list, random_state=None):
        """
        Tokenizes and converts SMILES strings into hypervectors using MoleHD logic.
        """
        seed = self.random_state if random_state is None else random_state
        
        if self.encoding_scheme == "characterwise":
            tokens = data_tokenize_characterwise(smiles_list, num_tokens=self.num_tokens)
        elif self.encoding_scheme == "atomwise":
            tokens = data_tokenize_atomwise(smiles_list, num_tokens=self.num_tokens)
        elif self.encoding_scheme == "smiles_pretrained":
            tokens = data_tokenize_smiles_pretrained(smiles_list, num_tokens=self.num_tokens)
        else:
            raise ValueError(f"Unsupported encoding scheme: {self.encoding_scheme}")
            
        data_HV = create_data_HV(
            tokens, 
            gramsize=self.gramsize, 
            num_tokens=self.num_tokens, 
            dim=self.dim, 
            max_pos=self.max_pos, 
            random_state=seed
        )
        return data_HV