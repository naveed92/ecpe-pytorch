import json
import torch

def lengths_to_mask(length, max_len=None, dtype=None):
    # length: B.
    # return B x max_len.
    # If max_len is None, then max of length will be used.

    assert len(length.shape) == 1, 'Length shape should be 1 dimensional.'
    max_len = max_len or length.max().item()
    mask = torch.arange(max_len, device=length.device,
                        dtype=length.dtype).expand(len(length), max_len) < length.unsqueeze(1)
    if dtype is not None:
        mask = torch.as_tensor(mask, dtype=dtype, device=length.device)
    return mask

def write_pair_data(file_name, doc_id, doc_len, y_pairs, pred_y_cause, pred_y_pos, x, sen_len, id2word):
    # Write predictions to file
    g = open(file_name, 'w')
    for i in range(len(doc_id)):
        g.write(str(doc_id[i]) + ' ' + str(doc_len[i]) + '\n')
        g.write(str(y_pairs[i]) + '\n')
        for j in range(doc_len[i]):
            clause = ''
            for k in range(sen_len[i][j]):
                clause = clause + id2word[x[i][j][k]] + ' '
            g.write(str(j+1) + ', ' + str(pred_y_pos[i][j]) + ', ' + str(pred_y_cause[i][j]) + ', ' + clause + '\n')
    print('write {} done'.format(file_name))

def dump_json(file, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(file, f, indent=4, ensure_ascii=False)
    print("Saved json to path: " + str(path))

def load_json(path):
    with open(path, 'rb') as f:
        data = json.load(f)
    print("Loaded json from path: " + str(path))
    return data

import numpy as np

def getmask(y, doc_len):
    """
    input(s) shape: [max_doc_len * max_doc_len, 2], doc_len
    output shape: [doc_len * doc_len, 2]
    """
    i = 0; j = 0
    max_doc_len = int(np.sqrt(y.shape[0]))
    y_mask = torch.zeros(doc_len * doc_len, 2)
    while j < doc_len**2:
        y_mask[j : j+doc_len] = y[i : i+doc_len]
        j += doc_len; i += max_doc_len
    return y_mask