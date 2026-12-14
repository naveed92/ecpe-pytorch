import torch
import torch.nn as nn
from torch.nn import functional as F

from src.data import gen_pos_embedding

from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from models.components import LstmSentEncoder, LstmDocEncoder

from src.utils import lengths_to_mask

# TODO: Finish model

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
    def __init__(self, emb_matrix, embedding_dim_pos, keep_prob1, keep_prob2, keep_prob3, n_hidden, n_class):
        super().__init__()
        
        _, self.embedding_dim = emb_matrix.shape
        self.embedding_dim_pos = embedding_dim_pos 

        self.keep_prob1 = keep_prob1
        self.keep_prob2 = keep_prob2
        self.keep_prob3 = keep_prob3
        
        self.n_hidden = n_hidden
        self.n_class = n_class
        
        self.sent_encoder = LstmSentEncoder(emb_matrix, n_hidden, keep_prob1)
        
        self.pair_linear1 = nn.Linear(4 * n_hidden + embedding_dim_pos, n_hidden // 2)
        self.pair_linear2 = nn.Linear(n_hidden // 2, n_class)
        
        # Pos Embedding Layer
        pos_matrix = gen_pos_embedding(dim=embedding_dim_pos)
        self.pos_embedding = nn.Embedding.from_pretrained(torch.FloatTensor(pos_matrix), freeze=False)
        
        self.ind_encoder = LstmDocEncoder(2 * n_hidden, n_hidden, keep_prob2, n_class)
        self.dep_encoder = LstmDocEncoder((2 * n_hidden) + n_class, n_hidden, keep_prob2, n_class)
        
    def get_pair_prediction(self, x1, x2, distance):
        """
        input(s) shape: [batch_size * doc_len, 2 * n_hidden], [batch_size * doc_len, 2 * n_hidden], 
                        [batch_size, doc_len * doc_len, embedding_dim_pos] 
        output shape: [batch_size, doc_len * doc_len, n_class]
        """     
        
        max_doc_len = x1.shape[1]
        
        x = create_pairs(x1, x2)
        # x is of shape (batch_size, max_doc_len * max_doc_len, 4 * n_hidden)
        
        # Positional embedding lookup
        distance = self.pos_embedding(distance)
        
        x_distance = torch.cat([x, distance.float()], -1)
        # x_distance is of shape (batch_size, max_doc_len * max_doc_len, 4 * n_hidden + embedding_dim_pos)
        
        x_distance = x_distance.reshape(-1, 4 * self.n_hidden + self.embedding_dim_pos)
        x_distance = F.dropout(x_distance, p=self.keep_prob3)
        # x is of shape (batch_size * max_doc_len * max_doc_len, 4 * n_hidden + embedding_dim_pos)
        
        pred_pair = F.softmax(self.pair_linear2(F.relu(self.pair_linear1(x_distance))), dim = -1)
        # pred_pair is of shape (batch_size * max_doc_len * max_doc_len, n_class)
        
        pred_pair = pred_pair.reshape(-1, max_doc_len * max_doc_len, self.n_class)
        # pred_pair is of shape (batch_size, max_doc_len * max_doc_len, n_class)
        
        return pred_pair
    
    def forward(self, x, sent_lens, doc_lens, distance):
        """ Same as ecpe interactive model
        input(s) shape: [batch_size, max_doc_len, max_sen_len], 
                        [batch_size, max_doc_len * max_doc_len, embedding_dim_pos]
        output(s) shape: [batch_size, max_doc_len, n_class], [batch_size, doc_len, n_class], 
                         [batch_size, max_doc_len * max_doc_len, n_class]
        """
        
        # Word level Encoding
        max_doc_len, max_sent_len = x.shape[1], x.shape[2]
        
        h_att = self.sent_encoder(x, sent_lens, max_sent_len)
        s = h_att.reshape(-1, max_doc_len, self.n_hidden * 2) # (batch_size, max_doc_len, n_hidden * 2)
        
        # x_ind, pred_ind = self.get_ind_prediction(s)
        x_ind, pred_ind = self.ind_encoder(s, doc_lens, max_doc_len, output_hidden=True)
        pred_ind = F.softmax(pred_ind, dim=-1)
        
        # Concat
        s_pred_cat = torch.cat([s, pred_ind], -1)
        
        # x_dep, pred_dep = self.get_dep_prediction(s_pred_cat)
        x_dep, pred_dep = self.dep_encoder(s_pred_cat, doc_lens, max_doc_len, output_hidden=True)
        pred_dep = F.softmax(pred_dep, dim=-1)
        
        # Pair prediction
        pred_pair = self.get_pair_prediction(x_ind, x_dep, distance)
        
        return pred_ind, pred_dep, pred_pair
    
    """
    def loss(self, x, sent_lens, doc_lens, distance, y_emotion, y_cause, y_pair):
        
        pred_ind, pred_dep, pred_pair = self.forward(x, sent_lens, doc_lens, distance)
        
        max_doc_len = sent_lens.shape[-1]
        doc_mask = lengths_to_mask(doc_lens, max_len=max_doc_len)
        weights = doc_mask.float().unsqueeze(2).repeat((1,1, self.n_class))
        
        emotion_loss = F.binary_cross_entropy(pred_ind.float(), y_emotion.float(), weight=weights, reduction='mean')
        cause_loss = F.binary_cross_entropy(pred_dep.float(), y_cause.float(), weight=weights, reduction='mean')
        
        pair_loss = F.binary_cross_entropy(pred_pair.float(), y_pair.float(), reduction='mean')
        
        # weighted loss function
        loss = (1.0 * emotion_loss) + (0.0 * cause_loss) + (0.0 * pair_loss)
        
        return loss
    """
    
        
