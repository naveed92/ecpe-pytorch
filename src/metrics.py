from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

import numpy as np
import torch

def to_numpy(array):
    array = array.cpu() if type(array) == torch.Tensor else array
    return np.array(array)

def compute_metrics(y_true, y_pred, mask=False, doc_len=None, average='binary'):
    """Compute metrics masked by document length"""

    # Cast to numpy
    y_true, y_pred = to_numpy(y_true), to_numpy(y_pred)
    
    # Mask
    if mask:
        doc_len = to_numpy(doc_len)
        true, pred = [], []
        for i, l in enumerate(doc_len):
            true.extend(y_true[i][:l])
            pred.extend(y_pred[i][:l])
    else:
        true = y_true
        pred = y_pred
    
    # Compute Metrics
    acc = accuracy_score(true, pred)
    p = precision_score(true, pred, average=average)
    r = recall_score(true, pred, average=average)
    f1 = f1_score(true, pred, average=average)
    
    return acc, p, r, f1

def pair_evaluation(y_true, y_pred, n):
    
    # Cast to numpy
    y_true, y_pred = to_numpy(y_true), to_numpy(y_pred)
    
    # Percentage of candidate pairs that are predicted as true
    keep_rate = sum(y_pred) / len(y_pred)
    
    ### Metrics for first filtering step
    o_p = sum(y_true) / len(y_true) # o_p gives us precision of first filtering step
    o_r = sum(y_true) / n # recall of first filtering step, also upper bound of recall
    o_f1 = (2 * o_p * o_r) / (o_p + o_r)
    
    ### Metrics after both filtering steps
    # if p, r, f1 are lower than o_p, o_r and o_f1, then the filtering is decreasing the performance
    n_correct = sum(y_true & y_pred)
    p = n_correct / sum(y_pred) # upper bound is 1.0, same as binary precision
    r = n_correct / n # upper bound is o_r, same as (binary_recall * o_r)
    f1 = (2 * p * r) / (p + r) # upper bound is (2 * r) / (1 + r)
    
    return p, r, f1, o_p, o_r, o_f1, keep_rate

### For E2E model ###
def classification_metrics(y_true, y_pred, doc_len):
    # Replace by compute_metrics
    
    # Convert one hot indices to labels
    _, true_indices = torch.max(true_y, 2)
    _, pred_indices = torch.max(pred_y, 2)
    
    # Mask
    true_indices_masked = []; pred_indices_masked = []
    for i in range(len(doc_len)):
        true_indices_masked.extend(true_indices[i, :doc_len[i]])
        pred_indices_masked.extend(pred_indices[i, :doc_len[i]])
        
    # Evaluate
    acc, p, r, f1 = compute_metrics(true_indices_masked, pred_indices_masked)
    
    return acc, p, r, f1
    
from src.utils import getmask
    
def pair_metrics(y_true, y_pred, doc_len):
    
    # Mask
    true_indices_masked_list = []; pred_indices_masked_list = []
    for i in range(len(doc_len)):
        true_y_masked = getmask(true_y[i].clone(), doc_len[i])
        pred_y_masked = getmask(pred_y[i].clone(), doc_len[i])
        _, true_indices_masked = torch.max(true_y_masked, 1)
        _, pred_indices_masked = torch.max(pred_y_masked, 1)
        true_indices_masked_list.extend(true_indices_masked)
        pred_indices_masked_list.extend(pred_indices_masked)
        
    # Evaluate
    acc, p, r, f1 = compute_metrics(true_indices_masked_list, pred_indices_masked_list)
    
    return acc, p, r, f1
