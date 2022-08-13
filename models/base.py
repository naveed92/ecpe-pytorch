import torch
import torch.nn as nn
import torch.nn.functional as F
from models.components import LstmSentEncoder, LstmDocEncoder

from src.utils import lengths_to_mask

class HBiLstmClassifier(nn.Module):
    
    def __init__(self, emb_matrix, s_lstm_dim=32, d_lstm_dim=32, n_class=2, p_dropout=0.2):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        
        self.p_dropout = p_dropout
        self.n_class = n_class

        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)
        self.doc_encoder = LstmDocEncoder(self.n_hidden, d_lstm_dim, p_dropout, n_class)
    
    def forward(self, x, sent_lens, doc_lens):

        # x -> (batch_size, max_doc_len, max_sent_len)
        # sent_lens -> (batch_size, max_doc_len)
        # doc_lens -> (batch_size)

        """Get max sentence and document lengths"""
        max_doc_len, max_sent_len = x.shape[1], x.shape[2]

        h_att = self.sent_encoder(x, sent_lens, max_sent_len)

        h_att_reshaped = h_att.reshape(-1, max_doc_len, self.n_hidden) # (batch_size, max_doc_len, n_hidden)

        h_out = self.doc_encoder(h_att_reshaped, doc_lens, max_doc_len)

        return h_out
        
    def loss(self, x, sent_lens, doc_lens, y):

        max_doc_len = sent_lens.shape[-1]
        
        h_out = self.forward(x, sent_lens, doc_lens)
        
        h_softmax = F.softmax(h_out, dim=2)
        
        doc_mask = lengths_to_mask(doc_lens, max_len=max_doc_len)

        weights = doc_mask.float().unsqueeze(2).repeat((1,1, self.n_class))

        loss = F.binary_cross_entropy(h_softmax.float(), y.float(), weight=weights, reduction='mean')
        
        return loss
    
    def predict(self, x, sent_lens, doc_lens):
        
        h_out = self.forward(x, sent_lens, doc_lens)
        pred = torch.argmax(h_out, dim=2)
        return pred


