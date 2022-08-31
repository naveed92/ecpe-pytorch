import torch
from utils import getmask

############################################ LOSS FUNCTION ###################################################
class ce_loss_aux(torch.nn.Module):
    def __init__(self):
        super(ce_loss_aux, self).__init__()

    def forward(self, y_true, y_pred, doc_len, diminish_factor=1.0):
        '''
        input(s) shape: [batch_size, doc_len, 2]
        output shape: []
        '''
        y_true = y_true.to('cpu'); y_pred = y_pred.to('cpu')
        loss = torch.autograd.Variable(torch.zeros([], dtype=torch.double))
        for i in range(len(doc_len)):
            y_true_masked = y_true[i, :doc_len[i]]; y_pred_masked = y_pred[i, :doc_len[i]].double()
            y_pred_masked_ones = torch.log(y_pred_masked[:, 1][y_true_masked[:, 1]==1.])
            y_pred_masked_zeros = torch.log(y_pred_masked[:, 0][y_true_masked[:, 0]==1.])
            pos_loss = -torch.sum(y_pred_masked_ones)
            neg_loss = -torch.sum(y_pred_masked_zeros)*diminish_factor
            loss += pos_loss + neg_loss
            # loss -= torch.sum(y_true_masked * torch.log(y_pred_masked))
        loss /= torch.sum(doc_len)
        loss.requires_grad_(True)
        return loss

class ce_loss_pair(torch.nn.Module):
    def __init__(self, diminish_factor):
        super(ce_loss_pair, self).__init__()
        self.diminish_factor = diminish_factor

    def forward(self, y_true, y_pred, doc_len):
        '''
        input(s) shape: [batch_size, doc_len, 2]
        output shape: []
        '''
        y_true = y_true.to('cpu'); y_pred = y_pred.to('cpu')
        loss = torch.autograd.Variable(torch.zeros([], dtype=torch.double))
        for i in range(len(doc_len)):
            y_true_masked = getmask(y_true[i].clone(), doc_len[i])
            y_pred_masked = getmask(y_pred[i].clone(), doc_len[i]).double()
            y_pred_masked_ones = torch.log(y_pred_masked[:, 1][y_true_masked[:, 1]==1])
            pos_loss = -torch.sum(y_pred_masked_ones)
            y_pred_masked_zeros = torch.log(y_pred_masked[:, 0][y_true_masked[:, 0]==1])
            neg_loss = -torch.sum(y_pred_masked_zeros)
            ############################## Give less weight to -ve examples ##############################
            neg_loss *= self.diminish_factor
            loss += pos_loss + neg_loss
            # y_pred_masked needs to be of dtype double
        loss /= torch.sum(doc_len)
        loss.requires_grad_(True)
        return loss