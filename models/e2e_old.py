import torch
import torch.nn as nn
from torch.nn import functional as F

from src.data import gen_pos_embedding

# TODO: Finish model

class Attention(nn.Module):
    """Attention module from https://github.com/Aaditya-Singh/E2E-ECPE"""
    def __init__(self, n_hidden, sen_len):
        super(Attention, self).__init__()
        self.n_hidden = n_hidden
        self.sen_len = sen_len
        self.linear1 = nn.Linear(n_hidden*2, n_hidden*2)
        self.linear2 = nn.Linear(n_hidden*2, 1)

    def forward(self, x):
        '''
        input shape: [batch_size * doc_len, sen_len, 2 * n_hidden]
        output shape: [batch_size * doc_len, 2 * n_hidden]
        '''
        x_tmp = x.reshape(-1, self.n_hidden*2)
        # x_tmp is of shape (batch_size * doc_len * sen_len, 2 * n_hidden)
        u = torch.tanh(self.linear1(x_tmp))
        # u is of shape (batch_size * doc_len * sen_len, 2 * n_hidden)
        alpha = self.linear2(u)
        # alpha is of shape (batch_size * doc_len * sen_len, 1)
        alpha = F.softmax(alpha.reshape(-1, 1, self.sen_len), dim = -1)
        # alpha is of shape (batch_size * doc_len, 1, sen_len)
        x = torch.matmul(alpha, x).reshape(-1, self.n_hidden*2)
        # x is of shape (batch_size * doc_len, 2 * n_hidden)
        return x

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

class E2E(nn.Module):
    def __init__(self, emb_matrix, embedding_dim_pos, sen_len, doc_len, keep_prob1, keep_prob2, keep_prob3, n_hidden, n_class):
        super().__init__()
        
        _, self.embedding_dim = emb_matrix.shape
        self.embedding_dim_pos = embedding_dim_pos 
        
        self.sen_len = sen_len
        self.doc_len = doc_len

        self.keep_prob1 = keep_prob1
        self.keep_prob2 = keep_prob2
        self.keep_prob3 = keep_prob3
        
        self.n_hidden = n_hidden
        self.n_class = n_class

        self.dropout1 = nn.Dropout(p = 1 - keep_prob1)
        self.dropout2 = nn.Dropout(p = 1 - keep_prob2)
        self.dropout3 = nn.Dropout(p = 1 - keep_prob3)
        
        self.relu = nn.ReLU()
        
        self.ind_linear = nn.Linear(2 * n_hidden, n_class)
        self.dep_linear = nn.Linear(2 * n_hidden, n_class)
        
        self.pair_linear1 = nn.Linear(4 * n_hidden + embedding_dim_pos, n_hidden // 2)
        self.pair_linear2 = nn.Linear(n_hidden // 2, n_class)
        
        # Embedding Layer
        self.embedding = nn.Embedding.from_pretrained(torch.FloatTensor(emb_matrix), freeze=False)
        
        # Pos Embedding Layer
        pos_matrix = gen_pos_embedding(dim=embedding_dim_pos)
        self.pos_embedding = nn.Embedding.from_pretrained(torch.FloatTensor(pos_matrix), freeze=False)
        
        self.word_bilstm = nn.LSTM(self.embedding_dim, n_hidden, batch_first = True, bidirectional = True)
        
        self.dep_bilstm = nn.LSTM((2 * n_hidden) + n_class, n_hidden, batch_first = True, bidirectional = True)
        self.ind_bilstm = nn.LSTM(2 * n_hidden, n_hidden, batch_first = True, bidirectional = True)
        
        self.attention = Attention(n_hidden, sen_len)

    def get_ind_prediction(self, x):
        """
        input shape: [batch_size, doc_len, 2 * n_hidden]
        output(s) shape: [batch_size, doc_len, 2 * n_hidden], [batch_size, doc_len, n_class]
        """
        x_context, _ = self.ind_bilstm(x.float()) # (batch_size, max_doc_len, 2 * n_hidden)
        x = x_context.reshape(-1, 2 * self.n_hidden)
        x = self.dropout2(x) # (batch_size * max_doc_len, 2 * n_hidden)
        pred_ind = self.ind_linear(x) # (batch_size * max_doc_len, n_class)
        pred_ind = pred_ind.reshape(-1, self.doc_len, self.n_class) # (batch_size, max_doc_len, n_class)
        
        return x_context, pred_ind

    def get_dep_prediction(self, x):
        """
        input shape: [batch_size, doc_len, 2 * n_hidden + n_class]
        output(s) shape: [batch_size, doc_len, 2 * n_hidden], [batch_size, doc_len, n_class]
        """
        x_context, _ = self.dep_bilstm(x.float()) # (batch_size, max_doc_len, 2 * n_hidden)
        x = x_context.reshape(-1, 2 * self.n_hidden)
        x = self.dropout2(x) # (batch_size * max_doc_len, 2 * n_hidden)
        pred_dep = self.dep_linear(x) # (batch_size * max_doc_len, n_class)
        pred_dep = pred_dep.reshape(-1, self.doc_len, self.n_class) # (batch_size, max_doc_len, n_class)
        
        return x_context, pred_dep

    def get_pair_prediction(self, x1, x2, distance):
        """
        input(s) shape: [batch_size * doc_len, 2 * n_hidden], [batch_size * doc_len, 2 * n_hidden], 
                        [batch_size, doc_len * doc_len, embedding_dim_pos] 
        output shape: [batch_size, doc_len * doc_len, n_class]
        """     
        x = create_pairs(x1, x2)
        # x is of shape (batch_size, max_doc_len * max_doc_len, 4 * n_hidden)
        
        # Positional embedding lookup
        distance = self.pos_embedding(distance)
        
        x_distance = torch.cat([x, distance.float()], -1)
        # x_distance is of shape (batch_size, max_doc_len * max_doc_len, 4 * n_hidden + embedding_dim_pos)
        x_distance = x_distance.reshape(-1, 4 * self.n_hidden + self.embedding_dim_pos)
        x_distance = self.dropout3(x_distance)
        # x is of shape (batch_size * max_doc_len * max_doc_len, 4 * n_hidden + embedding_dim_pos)
        pred_pair = self.pair_linear2(self.relu(self.pair_linear1(x_distance)))
        # pred_pair is of shape (batch_size * max_doc_len * max_doc_len, n_class)
        pred_pair = pred_pair.reshape(-1, self.doc_len * self.doc_len, self.n_class)
        # pred_pair is of shape (batch_size, max_doc_len * max_doc_len, n_class)
        return pred_pair
    
    def get_clause_embedding(self, x):
        """
        input shape: (batch_size, doc_len, sen_len)
        output shape: (batch_size, doc_len, 2 * n_hidden)
        """
        x = self.embedding(x) # (batch_size, doc_len, sen_len, embedding_dim)
        x = x.reshape(-1, self.sen_len, self.embedding_dim)
        x = self.dropout1(x) # (batch_size * max_doc_len, max_sen_len, embedding_dim)
        x, _ = self.word_bilstm(x.float()) # (batch_size * max_doc_len, max_sen_len, 2 * n_hidden)
        s = self.attention(x).reshape(-1, self.doc_len, 2 * self.n_hidden) # (batch_size, max_doc_len, 2 * n_hidden)
        return s
    
    def forward(self, x, distance):
        """
        input(s) shape: [batch_size, doc_len, sen_len], 
                        [batch_size, doc_len * doc_len, embedding_dim_pos]
        output(s) shape: [batch_size, doc_len, n_class], [batch_size, doc_len, n_class], 
                         [batch_size, doc_len * doc_len, n_class]
        """
        s = self.get_clause_embedding(x)
        x_ind, h_ind = self.get_ind_prediction(s)
        pred_ind = F.softmax(h_ind, dim=-1)
        s_pred_cat = torch.cat([s, pred_ind], 2)
        x_dep, h_dep = self.get_dep_prediction(s_pred_cat)
        h_pair = self.get_pair_prediction(x_ind, x_dep, distance)
        return h_ind, h_dep, h_pair
    
    def predict(self, h_ind, h_dep, h_pair):
        y_ind = torch.argmax(h_ind, dim=-1)
        y_dep = torch.argmax(h_dep, dim=-1)
        y_pair = torch.argmax(h_pair, dim=-1)
        return y_ind, y_dep, y_pair
        
        
