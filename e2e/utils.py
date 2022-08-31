import numpy as np
import torch

from torch.nn import functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

############################################ EMBEDDING LOOKUP ################################################
def embedding_lookup(word_embedding, x):
    '''
    input(s) shape: [num_words, embedding_dim], [batch_size, doc_len, sen_len]
    output shape: [batch_size, doc_len, sen_len, embedding_dim]
    '''
    # x = F.embedding(torch.from_numpy(x).type(torch.LongTensor), torch.from_numpy(word_embedding))
    x = F.embedding(x.type(torch.LongTensor), word_embedding).to(device)
    return x

############################################## GET MASK ######################################################
def getmask(y, doc_len):
    '''
    input(s) shape: [max_doc_len * max_doc_len, 2], doc_len
    output shape: [doc_len * doc_len, 2]
    '''
    i = 0; j = 0
    max_doc_len = int(np.sqrt(y.shape[0]))
    y_mask = torch.zeros(doc_len * doc_len, 2)
    while j < doc_len**2:
        y_mask[j : j+doc_len] = y[i : i+doc_len]
        j += doc_len; i += max_doc_len
    return y_mask

########################################## CREATE PAIRS ######################################################
def create_pairs(x1, x2):
    '''
    input(s) shape: [batch_size, doc_len, 2 * n_hidden]
    output shape: [batch_size, doc_len * doc_len, 4 * n_hidden]
    '''  
    iters = 0
    for i in range(x1.shape[1]):
        for j in range(x2.shape[1]):
            x3_tmp = torch.cat([x1[:, i, :], x2[:, j, :]], dim=1).unsqueeze(1)
            if iters :
                x3 = torch.cat([x3, x3_tmp], dim=1)
            else :
                x3 = x3_tmp
            iters += 1
    return x3

############################################ DATA GEN ########################################################
def batch_index(length, batch_size, test=False):
    index = list(range(length))
    if test == False:
        np.random.shuffle(index)
    for i in range(int((length + batch_size -1)/batch_size)):
        ret = index[i * batch_size : (i + 1) * batch_size]
        if test == False and len(ret) < batch_size : break
        yield ret

def get_batch_data_pair(x, sen_len, doc_len, y_position, y_cause, y_pair, distance, batch_size, test=False):
    for index in batch_index(len(y_cause), batch_size, test):
        feed_list = [x[index], sen_len[index], doc_len[index], y_position[index], y_cause[index], \
        y_pair[index], distance[index]]
        yield feed_list, len(index)
