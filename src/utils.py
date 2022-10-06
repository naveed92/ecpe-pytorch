import json
import torch
import numpy as np

def to_numpy(array):
    array = array.cpu() if type(array) == torch.Tensor else array
    return np.array(array)

def lengths_to_mask(length, max_len=None, dtype=None):
    """
    Given a 1D tensor of lengths and a max length variable, return a 2D binary mask tensor
    If length has B elements, then output will have dimension (B, max_len)
    If max_len is None, then largest value in length will be used instead
    """

    # assert that length should be a 1-dimensional
    assert len(length.shape) == 1
    
    # Calculate max length if not given
    max_len = max_len or length.max().item()
    
    # Compute mask
    mask = torch.arange(max_len, device=length.device,
                        dtype=length.dtype).expand(len(length), max_len) < length.unsqueeze(1)
    
    # If dtype is given, cast to it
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

def get_2d_mask(y, doc_len):
    """Calculate a 2D mask on document pairs
    
    Assuming a document with length doc_len which is now padded to max_doc_len
    We then take all pairs of sentences in this document and assign a label y
    
    y will now have shape (max_doc_len * max_doc_len, 2)
    and doc_len is a integer containing the true document length
    
    Now we need to recover the original document 
    with shape (doc_len * doc_len, 2)
    
    Arguments:
        y (torch.Tensor):
            Binary label tensor with shape (max_doc_len * max_doc_len, 2)
            
        doc_len (int):
            integer denoting true document length
            doc_len must be equal to or less than sqrt(y.shape[0])
            
    Returns:
        y_mask (torch.Tensor):
            Binary label tensor with shape (doc_len * doc_len, 2)
    
    """
    
    # Recover max doc len
    max_doc_len = int(np.sqrt(y.shape[0]))
    
    # Output container
    y_mask = torch.zeros(doc_len * doc_len, 2)
    
    # We copy values from original tensor to the masked tensor
    i = 0
    j = 0
    while j < doc_len ** 2:
        y_mask[j : j + doc_len] = y[i : i + doc_len]
        j += doc_len
        i += max_doc_len
    
    return y_mask