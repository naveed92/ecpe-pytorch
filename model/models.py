import torch
import torch.nn.functional as F
from model.components import LstmSentEncoder, LstmDocEncoder

# TODO: multitask classifier loss and predict are duplicated, better to inherit from base class

class HBiLstmClassifier(nn.Module):
    
    def __init__(self, emb_matrix, max_doc_len, s_lstm_dim=32, d_lstm_dim=32, n_class=2, p_dropout=0.2):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        
        self.p_dropout = p_dropout
        self.n_class = n_class
        self.max_doc_len = max_doc_len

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
        
        h_out = self.forward(x, sent_lens, doc_lens)
        
        h_softmax = F.softmax(h_out, dim=2)
        
        doc_mask = lengths_to_mask(doc_lens, max_len=self.max_doc_len)

        # doc_mask = lengths_to_mask(doc_lens)

        weights = doc_mask.float().unsqueeze(2).repeat((1,1, self.n_class))

        loss = F.binary_cross_entropy(h_softmax.float(), y.float(), weight=weights, reduction='mean')
        
        """Loss functon"""
        
        # Sum of all document lengths in mini-batch
        # valid_num = tf.cast(tf.reduce_sum(doc_len), dtype=tf.float32)
        
        return loss
    
    def predict(self, x, sent_lens, doc_lens):
        
        h_out = self.forward(x, sent_lens, doc_lens)
        pred = torch.argmax(h_out, dim=2)
        return pred

class IndependentMultitaskClassifier(nn.Module):
    
    def __init__(self, emb_matrix, max_doc_len, s_lstm_dim=32, d_lstm_dim=32, 
                 n_class=2, p_dropout=0.2, w_emotion=0.5, w_cause=0.5):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        
        self.p_dropout = p_dropout
        self.n_class = n_class
        self.max_doc_len = max_doc_len

        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)

        self.w_emotion = 0.5
        self.w_cause = 0.5
        
        self.emotion_encoder = LstmDocEncoder(self.n_hidden, d_lstm_dim, p_dropout)
        self.cause_encoder = LstmDocEncoder(self.n_hidden, d_lstm_dim, p_dropout)
    
    def forward(self, x, sent_lens, doc_lens):

        # x -> (batch_size, max_doc_len, max_sent_len)
        # sent_lens -> (batch_size, max_doc_len)
        # doc_lens -> (batch_size)

        """Get max sentence and document lengths"""
        # TODO: compute these directly in encoders
        max_doc_len, max_sent_len = x.shape[1], x.shape[2]

        h_att = self.sent_encoder(x, sent_lens, max_sent_len)

        h_att_reshaped = h_att.reshape(-1, max_doc_len, self.n_hidden) # (batch_size, max_doc_len, n_hidden)

        h_emotion = self.emotion_encoder(h_att_reshaped, doc_lens, max_doc_len)
        h_cause = self.cause_encoder(h_att_reshaped, doc_lens, max_doc_len)

        return h_emotion, h_cause
        
    def loss(self, x, sent_lens, doc_lens, y_emotion, y_cause):

        doc_mask = lengths_to_mask(doc_lens, max_len=self.max_doc_len)
        weights = doc_mask.float().unsqueeze(2).repeat((1,1, self.n_class))

        h_emotion, h_cause = self.forward(x, sent_lens, doc_lens)

        h_emotion_s = F.softmax(h_emotion, dim=2)
        h_cause_s = F.softmax(h_cause, dim=2)

        emotion_loss = F.binary_cross_entropy(h_emotion_s.float(), y_emotion.float(), weight=weights, reduction='mean')
        cause_loss = F.binary_cross_entropy(h_cause_s.float(), y_cause.float(), weight=weights, reduction='mean')

        # TODO: Apply L2 Regularization by changing weight_decay parameter
        loss = (self.w_emotion * emotion_loss) + (self.w_cause * cause_loss)
        
        return loss
    
    def predict(self, x, sent_lens, doc_lens):
        h_emotion, h_cause = self.forward(x, sent_lens, doc_lens)
        pred_emotion = torch.argmax(h_emotion, dim=2)
        pred_cause = torch.argmax(h_cause, dim=2)
        return pred_emotion, pred_cause

class InteractiveECMultitaskClassifier(nn.Module):

    def __init__(self, emb_matrix, max_doc_len, s_lstm_dim=32, d_lstm_dim=32, 
                 n_class=2, p_dropout=0.2, w_emotion=0.5, w_cause=0.5):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        
        self.p_dropout = p_dropout
        self.n_class = n_class
        self.max_doc_len = max_doc_len

        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)

        self.w_emotion = 0.5
        self.w_cause = 0.5
        
        self.emotion_encoder = LstmDocEncoder(self.n_hidden, d_lstm_dim, p_dropout)

        """interEC: Modified for Cause"""
        self.cause_encoder = LstmDocEncoder(self.n_hidden + self.n_class, d_lstm_dim, p_dropout)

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

        h_emotion = self.emotion_encoder(h_att_reshaped, doc_lens, max_doc_len)

        """interEC: concat step for cause"""
        h_concat = torch.cat((h_att_reshaped, h_emotion), -1) # (batch_size, max_doc_len, n_hidden + n_class)
        h_cause = self.cause_encoder(h_concat, doc_lens, max_doc_len)

        return h_emotion, h_cause

    def loss(self, x, sent_lens, doc_lens, y_emotion, y_cause):

        doc_mask = lengths_to_mask(doc_lens, max_len=self.max_doc_len)
        weights = doc_mask.float().unsqueeze(2).repeat((1,1, self.n_class))

        h_emotion, h_cause = self.forward(x, sent_lens, doc_lens)

        h_emotion_s = F.softmax(h_emotion, dim=2)
        h_cause_s = F.softmax(h_cause, dim=2)

        emotion_loss = F.binary_cross_entropy(h_emotion_s.float(), y_emotion.float(), weight=weights, reduction='mean')
        cause_loss = F.binary_cross_entropy(h_cause_s.float(), y_cause.float(), weight=weights, reduction='mean')

        # TODO: Apply L2 Regularization by changing weight_decay parameter
        loss = (self.w_emotion * emotion_loss) + (self.w_cause * cause_loss)
        
        return loss

    def predict(self, x, sent_lens, doc_lens):
        h_emotion, h_cause = self.forward(x, sent_lens, doc_lens)
        pred_emotion = torch.argmax(h_emotion, dim=2)
        pred_cause = torch.argmax(h_cause, dim=2)
        return pred_emotion, pred_cause

class InteractiveCEMultitaskClassifier(nn.Module):

    def __init__(self, emb_matrix, max_doc_len, s_lstm_dim=32, d_lstm_dim=32, 
                 n_class=2, p_dropout=0.2, w_emotion=0.5, w_cause=0.5):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        
        self.p_dropout = p_dropout
        self.n_class = n_class
        self.max_doc_len = max_doc_len

        self.sent_encoder = LstmSentEncoder(emb_matrix, s_lstm_dim, p_dropout)

        self.w_emotion = 0.5
        self.w_cause = 0.5
        
        """interCE: Modified for Cause"""
        self.emotion_encoder = LstmDocEncoder(self.n_hidden + self.n_class, d_lstm_dim, p_dropout)

        self.cause_encoder = LstmDocEncoder(self.n_hidden + self.n_class, d_lstm_dim, p_dropout)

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

        """interCE: concat step for cause"""
        h_cause = self.cause_encoder(h_att_reshaped, doc_lens, max_doc_len)

        h_concat = torch.cat((h_att_reshaped, h_cause), -1) # (batch_size, max_doc_len, n_hidden + n_class)
        
        h_emotion = self.emotion_encoder(h_concat, doc_lens, max_doc_len)

        return h_emotion, h_cause

    def loss(self, x, sent_lens, doc_lens, y_emotion, y_cause):

        doc_mask = lengths_to_mask(doc_lens, max_len=self.max_doc_len)
        weights = doc_mask.float().unsqueeze(2).repeat((1,1, self.n_class))

        h_emotion, h_cause = self.forward(x, sent_lens, doc_lens)

        h_emotion_s = F.softmax(h_emotion, dim=2)
        h_cause_s = F.softmax(h_cause, dim=2)

        emotion_loss = F.binary_cross_entropy(h_emotion_s.float(), y_emotion.float(), weight=weights, reduction='mean')
        cause_loss = F.binary_cross_entropy(h_cause_s.float(), y_cause.float(), weight=weights, reduction='mean')

        # TODO: Apply L2 Regularization by changing weight_decay parameter
        loss = (self.w_emotion * emotion_loss) + (self.w_cause * cause_loss)
        
        return loss

    def predict(self, x, sent_lens, doc_lens):
        h_emotion, h_cause = self.forward(x, sent_lens, doc_lens)
        pred_emotion = torch.argmax(h_emotion, dim=2)
        pred_cause = torch.argmax(h_cause, dim=2)
        return pred_emotion, pred_cause
