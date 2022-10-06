import torch
from src.utils import get_2d_mask
from torch.nn import functional as F

class ce_loss_aux(torch.nn.Module):
    
    def __init__(self):
        super().__init__()

    def forward(self, y_true, y_pred, doc_len, diminish_factor=1.0):
        '''
        input(s) shape: [batch_size, doc_len, 2]
        output shape: []
        '''
        y_true = y_true.cpu()
        y_pred = y_pred.cpu()
        doc_len = doc_len.cpu()
        
        loss = torch.autograd.Variable(torch.zeros([], dtype=torch.double))
        
        for i in range(len(doc_len)):
            y_true_masked = y_true[i, :doc_len[i]]
            y_pred_masked = y_pred[i, :doc_len[i]].double()
            
            y_pred_masked_ones = torch.log(y_pred_masked[:, 1][y_true_masked[:, 1] == 1.])
            y_pred_masked_zeros = torch.log(y_pred_masked[:, 0][y_true_masked[:, 0] == 1.])
            pos_loss = -torch.sum(y_pred_masked_ones)
            neg_loss = -torch.sum(y_pred_masked_zeros) * diminish_factor
            loss += pos_loss + neg_loss
            # loss -= torch.sum(y_true_masked * torch.log(y_pred_masked))
            
        loss /= torch.sum(doc_len)
        loss.requires_grad_(True)
        return loss

class ce_loss_pair(torch.nn.Module):
    
    def __init__(self, diminish_factor):
        super().__init__()
        self.diminish_factor = diminish_factor

    def forward(self, y_true, y_pred, doc_len):
        '''
        input(s) shape: [batch_size, doc_len, 2]
        output shape: []
        '''
        y_true = y_true.cpu()
        y_pred = y_pred.cpu()
        doc_len = doc_len.cpu()
        
        loss = torch.autograd.Variable(torch.zeros([], dtype=torch.double))
        
        for i in range(len(doc_len)):
            y_true_masked = get_2d_mask(y_true[i].clone(), doc_len[i])
            y_pred_masked = get_2d_mask(y_pred[i].clone(), doc_len[i]).double()
            
            y_pred_masked_ones = torch.log(y_pred_masked[:, 1][y_true_masked[:, 1] == 1])
            pos_loss = -torch.sum(y_pred_masked_ones)
            
            y_pred_masked_zeros = torch.log(y_pred_masked[:, 0][y_true_masked[:, 0] == 1])
            neg_loss = -torch.sum(y_pred_masked_zeros)
            
            ############################## Give less weight to -ve examples ##############################
            neg_loss *= self.diminish_factor
            loss += pos_loss + neg_loss
            # y_pred_masked needs to be of dtype double
            
        loss /= torch.sum(doc_len)
        loss.requires_grad_(True)
        return loss
    
class ce_loss_weighted(torch.nn.Module):
    
    def __init__(self, weight_first, weight_second, weight_pair, diminish_factor):
        super().__init__()
        
        self.weight_first = weight_first
        self.weight_second = weight_second
        self.weight_pair = weight_pair
        self.diminish_factor = diminish_factor
        
        self.classification_loss = ce_loss_aux()
        self.pair_loss = ce_loss_pair(self.diminish_factor)
        
    def forward(self, y_true_first, y_true_second, y_true_pair, h_pred_first, h_pred_second, h_pred_pair, doc_lens):
        
        # Apply Softmax
        h_pred_first = F.softmax(h_pred_first, dim=-1)
        h_pred_second = F.softmax(h_pred_second, dim=-1)
        h_pred_pair = F.softmax(h_pred_pair, dim=-1)
        
        # Compute Loss Components
        loss_first = self.classification_loss(y_true_first, h_pred_first, doc_lens)
        loss_second = self.classification_loss(y_true_second, h_pred_second, doc_lens)
        loss_pair = self.pair_loss(y_true_pair, h_pred_pair, doc_lens)
        
        # Compute weighted loss
        loss = (loss_first * self.weight_first) + (loss_second * self.weight_second) + (loss_pair * self.weight_pair)
        return loss