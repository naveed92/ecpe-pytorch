""" Utility functions for sentence level dynamic padding"""

from src.padding import pad_sequences

def augment_doc(doc, oov_token = 'OOV'):

    doc['doc_len'] = len(doc['sentences'])

    for sent in doc['sentences']:
        sent['sen_len'] = len(sent['tokens'])
        sent['tokens_idx'] = [word2id[token] if token in word2id else word2id[oov_token] for token in sent['tokens']]

        sent['emotion_label'] = 1 if sent['emotion'] != 'null' else 0
        sent['cause_label'] = 1 if sent['phrase'] != 'null' else 0        
        
    return doc

def collate_fn(batch):
    
    # Get data
    x = [[sent['tokens_idx'] for sent in doc['sentences']] for doc in batch]
    doc_lens = [doc['doc_len'] for doc in batch]

    # Pad data
    x_padded, sen_lens_padded = pad_sequences(x, word2id['PAD'], nlevels=2)

    y_emotion_padded = np.zeros(shape=(len(batch), max(doc_lens), 2))
    y_cause_padded = np.zeros(shape=(len(batch), max(doc_lens), 2))

    for i, doc in enumerate(batch):
        for j, sent in enumerate(doc['sentences']):
            y_emotion_padded[i][j][sent['emotion_label']] = 1
            y_cause_padded[i][j][sent['cause_label']] = 1

    # convert data
    x_ = torch.LongTensor(x_padded)
    y_emotion_ = torch.LongTensor(y_emotion_padded)
    y_cause_ = torch.LongTensor(y_cause_padded)
    sen_lens_ = torch.LongTensor(sen_lens_padded)
    doc_lens_ = torch.LongTensor(doc_lens)
    
    return x_, y_emotion_, y_cause_, sen_lens_, doc_lens_