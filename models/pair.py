import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import gen_pos_embedding
from models.components import LstmSentEncoder

class EcpePairClassifier(nn.Module):
    
    def __init__(self, emb_matrix, s_lstm_dim=32, embedding_dim_pos=50, p_dropout=0.2):
        super().__init__()
        self.n_class = 2
        self.s_lstm_dim = s_lstm_dim
        self.embedding_dim_pos = embedding_dim_pos
        self.p_dropout = p_dropout
        pos_matrix = gen_pos_embedding(dim=embedding_dim_pos)
        self.pos_embedding = nn.Embedding.from_pretrained(torch.FloatTensor(pos_matrix), freeze=False)
        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)
        self.pred_layer = nn.Linear(4 * s_lstm_dim + embedding_dim_pos, self.n_class)
        
    def forward(self, x, sent_lens, dists):
        # x.shape -> (batch_size, 2, max_sent_len)
        # sent_lens.shape -> (batch_size, 2)
        # dists.shape -> (batch_size)
        max_sent_len = x.shape[-1]
        p_embed = self.pos_embedding(dists) # (batch_size, p_embed_size)
        h_att = self.sent_encoder(x, sent_lens, max_sent_len) # (batch_size * 2, s_lstm_dim * 2)
        h_att_reshaped = h_att.reshape(-1, 2, self.s_lstm_dim*2) # (batch_size, 2, s_lstm_dim*2)
        h_pair = h_att_reshaped.reshape(-1, self.s_lstm_dim*4) # (batch_size, s_lstm_dim*4)
        h_concat = torch.concat([h_pair, p_embed], dim=1) # (batch_size, s_lstm_dim*4 + p_embed_size)
        h_dropout = F.dropout(h_concat, p=0.2)
        h_out = self.pred_layer(h_dropout) # (batch_size, 2)
        return h_out
    
    def loss(self, x, sent_lens, dists, y):
        h_out = self.forward(x, sent_lens, dists)
        h_softmax = F.softmax(h_out, dim=1)
        loss = F.binary_cross_entropy(h_softmax.float(), y.float(), reduction='mean')
        return loss
    
    def predict(self, x):
        h_out = self.forward(x, sent_lens, dists)
        pred = torch.argmax(h_out, dim=2)
        return pred

class DqanPairClassifier(nn.Module):
    
    def __init__(self, emb_matrix, s_lstm_dim=32, embedding_dim_pos=50, p_dropout=0.2):
        super().__init__()
        self.n_class = 2
        self.s_lstm_dim = s_lstm_dim
        self.embedding_dim_pos = embedding_dim_pos
        self.p_dropout = p_dropout
        pos_matrix = gen_pos_embedding(dim=embedding_dim_pos)
        self.pos_embedding = nn.Embedding.from_pretrained(torch.FloatTensor(pos_matrix), freeze=False)
        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)
        self.pred_layer = nn.Linear(4 * s_lstm_dim + embedding_dim_pos, self.n_class)
        
    def forward(self, x, sent_lens, dists):
        # x.shape -> (batch_size, 2, max_sent_len)
        # sent_lens.shape -> (batch_size, 2)
        # dists.shape -> (batch_size)
        max_sent_len = x.shape[-1]
        p_embed = self.pos_embedding(dists) # (batch_size, p_embed_size)
        h_att = self.sent_encoder(x, sent_lens, max_sent_len) # (batch_size * 2, s_lstm_dim * 2)
        h_att_reshaped = h_att.reshape(-1, 2, self.s_lstm_dim*2) # (batch_size, 2, s_lstm_dim*2)
        h_pair = h_att_reshaped.reshape(-1, self.s_lstm_dim*4) # (batch_size, s_lstm_dim*4)
        h_concat = torch.concat([h_pair, p_embed], dim=1) # (batch_size, s_lstm_dim*4 + p_embed_size)
        h_dropout = F.dropout(h_concat, p=0.2)
        h_out = self.pred_layer(h_dropout) # (batch_size, 2)
        return h_out
    
    def loss(self, x, sent_lens, dists, y):
        h_out = self.forward(x, sent_lens, dists)
        h_softmax = F.softmax(h_out, dim=1)
        loss = F.binary_cross_entropy(h_softmax.float(), y.float(), reduction='mean')
        return loss
    
    def predict(self, x):
        h_out = self.forward(x, sent_lens, dists)
        pred = torch.argmax(h_out, dim=2)
        return pred