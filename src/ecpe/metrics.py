from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import torch

from src.utils import to_numpy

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

from src.utils import get_2d_mask
    
def pair_metrics(y_true, y_pred, doc_len):
    """ Apply 2D mask on sentence pair label tensors and compute metrice
    
    Arguments:
        y_true (torch.Tensor):
            Binary Label Tensor with shape (batch_size, max_doc_len * max_doc_len, 2)
            
        y_pred (torch.Tensor):
            * same as y_true
            
        doc_len (torch.Tensor):
            Tensor with shape (batch_size) containing document lengths
    """
    
    # Mask
    true_indices_masked_list = []
    pred_indices_masked_list = []
    
    for i in range(len(doc_len)):
        y_true_masked = get_2d_mask(y_true[i].clone(), doc_len[i])
        y_pred_masked = get_2d_mask(y_pred[i].clone(), doc_len[i])
        
        true_indices_masked = torch.argmax(y_true_masked, dim=-1)
        pred_indices_masked = torch.argmax(y_pred_masked, dim=-1)
        
        true_indices_masked_list.extend(true_indices_masked)
        pred_indices_masked_list.extend(pred_indices_masked)
        
    # Evaluate
    acc, p, r, f1 = compute_metrics(true_indices_masked_list, pred_indices_masked_list)
    
    return acc, p, r, f1
