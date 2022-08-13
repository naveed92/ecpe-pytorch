import torch
import torch.nn as nn
import torch.nn.functional as F
from models.components import LstmSentEncoder, LstmDocEncoder

from src.utils import lengths_to_mask

# TODO: fix duplicate code in __init__

class MultitaskClassifier(nn.Module):

    def __init__(self):
        super().__init__()

    def loss(self, x, sent_lens, doc_lens, y_first, y_second):

        max_doc_len = sent_lens.shape[-1]

        doc_mask = lengths_to_mask(doc_lens, max_len=max_doc_len)
        weights = doc_mask.float().unsqueeze(2).repeat((1,1, self.n_class))

        h_first, h_second = self.forward(x, sent_lens, doc_lens)

        h_first_s = F.softmax(h_first, dim=2)
        h_second_s = F.softmax(h_second, dim=2)

        first_loss = F.binary_cross_entropy(h_first_s.float(), y_first.float(), weight=weights, reduction='mean')
        second_loss = F.binary_cross_entropy(h_second_s.float(), y_second.float(), weight=weights, reduction='mean')

        # TODO: Apply L2 Regularization by changing weight_decay parameter
        loss = (self.w_first * first_loss) + (self.w_second * second_loss)
        
        return loss
    
    def predict(self, x, sent_lens, doc_lens):
        h_first, h_second = self.forward(x, sent_lens, doc_lens)
        pred_first = torch.argmax(h_first, dim=2)
        pred_second = torch.argmax(h_second, dim=2)
        return pred_first, pred_second

class IndependentMultitaskClassifier(MultitaskClassifier):
    
    def __init__(self, emb_matrix, s_lstm_dim=32, d_lstm_dim=32, 
                 n_class=2, p_dropout=0.2, w_first=0.5, w_second=0.5):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        
        self.p_dropout = p_dropout
        self.n_class = n_class

        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)

        self.w_first = w_first
        self.w_second = w_second
        
        ### independent ###
        self.first_encoder = LstmDocEncoder(self.n_hidden, d_lstm_dim, p_dropout)
        self.second_encoder = LstmDocEncoder(self.n_hidden, d_lstm_dim, p_dropout)
    
    def forward(self, x, sent_lens, doc_lens):

        # x -> (batch_size, max_doc_len, max_sent_len)
        # sent_lens -> (batch_size, max_doc_len)
        # doc_lens -> (batch_size)

        """Get max sentence and document lengths"""
        # TODO: compute these directly in encoders
        max_doc_len, max_sent_len = x.shape[1], x.shape[2]

        h_att = self.sent_encoder(x, sent_lens, max_sent_len)

        h_att_reshaped = h_att.reshape(-1, max_doc_len, self.n_hidden) # (batch_size, max_doc_len, n_hidden)

        ### independent doc encoders ###
        h_first = self.first_encoder(h_att_reshaped, doc_lens, max_doc_len)
        h_second = self.second_encoder(h_att_reshaped, doc_lens, max_doc_len)

        return h_first, h_second

class InteractiveMultitaskClassifier(MultitaskClassifier):

    def __init__(self, emb_matrix, s_lstm_dim=32, d_lstm_dim=32, 
                 n_class=2, p_dropout=0.2, w_first=0.5, w_second=0.5):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        
        self.p_dropout = p_dropout
        self.n_class = n_class

        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)

        self.w_first = w_first
        self.w_second = w_second

        """interactive: Modified for second"""
        self.first_encoder = LstmDocEncoder(self.n_hidden, d_lstm_dim, p_dropout)
        self.second_encoder = LstmDocEncoder(self.n_hidden + self.n_class, d_lstm_dim, p_dropout)

    def forward(self, x, sent_lens, doc_lens):

        # TODO: In progress

        # x -> (batch_size, max_doc_len, max_sent_len)
        # sent_lens -> (batch_size, max_doc_len)
        # doc_lens -> (batch_size)

        """Get max sentence and document lengths"""
        # TODO: compute these directly in encoders
        max_doc_len, max_sent_len = x.shape[1], x.shape[2]

        h_att = self.sent_encoder(x, sent_lens, max_sent_len)

        h_att_reshaped = h_att.reshape(-1, max_doc_len, self.n_hidden) # (batch_size, max_doc_len, n_hidden)

        """interactive: concat step for second"""
        h_first = self.first_encoder(h_att_reshaped, doc_lens, max_doc_len)
        h_concat = torch.cat((h_att_reshaped, h_first), -1) # (batch_size, max_doc_len, n_hidden + n_class)
        h_second = self.second_encoder(h_concat, doc_lens, max_doc_len)

        return h_first, h_second
