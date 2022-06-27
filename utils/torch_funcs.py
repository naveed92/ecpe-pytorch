"""Torch Prep"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import torch.nn.functional as F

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

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def compute_metrics(pred_y, true_y, doc_len, average='binary'): 
    true, pred = [], []
    for i, l in enumerate(doc_len):
        true.extend(true_y[i][:l])
        pred.extend(pred_y[i][:l])
    true, pred = np.array(true), np.array(pred)
    acc = precision_score(true, pred, average='micro')
    p = precision_score(true, pred, average=average)
    r = recall_score(true, pred, average=average)
    f1 = f1_score(true, pred, average=average)
    return acc, p, r, f1

# from utils.tf_funcs import get_weight_variable, att_var, biLSTM, batch_index
# from absl import app, flags

def get_pair_data(file_name, doc_id, doc_len, y_pairs, pred_y_cause, pred_y_pos, x, sen_len, word_idx_rev):
    # Write predictions to file
    g = open(file_name, 'w')
    for i in range(len(doc_id)):
        g.write(doc_id[i]+' '+str(doc_len[i])+'\n')
        g.write(str(y_pairs[i])+'\n')
        for j in range(doc_len[i]):
            clause = ''
            for k in range(sen_len[i][j]):
                clause = clause + word_idx_rev[x[i][j][k]] + ' '
            g.write(str(j+1)+', '+str(pred_y_pos[i][j])+', '+str(pred_y_cause[i][j])+', '+clause+'\n')
    print('write {} done'.format(file_name))