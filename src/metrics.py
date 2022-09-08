from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import numpy as np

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

def binary_metrics(y_true, y_pred):
    pred = np.array(y_pred)
    true = np.array(y_true)
    
    r = recall_score(true, pred)
    p = precision_score(true, pred)
    f1 = f1_score(true, pred)
    acc = accuracy_score(true, pred)
    
    return acc, p, r, f1

def pair_evaluation(pair_id_all, pair_id, pred_y):
    pair_id_filtered = []
    for i in range(len(pair_id)):
        if pred_y[i]:
            pair_id_filtered.append(pair_id[i]) # pred positive
    keep_rate = len(pair_id_filtered)/(len(pair_id)+1e-8)
    s1, s2, s3 = set(pair_id_all), set(pair_id), set(pair_id_filtered)
    o_acc_num = len(s1 & s2)
    acc_num = len(s1 & s3)      # true positive
    o_p, o_r = o_acc_num/(len(s2)+1e-8), o_acc_num/(len(s1)+1e-8)
    p, r = acc_num/(len(s3)+1e-8), acc_num/(len(s1)+1e-8)
    f1, o_f1 = 2*p*r/(p+r+1e-8), 2*o_p*o_r/(o_p+o_r+1e-8)
    
    return p, r, f1, o_p, o_r, o_f1, keep_rate
