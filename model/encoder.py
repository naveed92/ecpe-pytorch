"""Model Class"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.utils import lengths_to_mask

# TODO: Separate reshaping part from sent encoder
# TODO: Separate attention module
# TODO: Modularize lstm layer
# TODO: Move embedding to after reshape

class LstmSentEncoder(nn.Module):
    
    def __init__(self, emb_matrix, s_lstm_dim=32, p_dropout=0.2):
        super().__init__()

        self.n_hidden = s_lstm_dim * 2
        self.p_dropout = p_dropout
        self.s_lstm_dim = s_lstm_dim
        n_vocab, embed_dim = emb_matrix.shape

        # Embedding Layer
        self.embedding = nn.Embedding.from_pretrained(torch.FloatTensor(emb_matrix), freeze=False)
        
        # Attention layers
        self.word_att_1 = nn.Linear(self.n_hidden, self.n_hidden, bias=True)
        self.word_att_2 = nn.Linear(self.n_hidden, 1, bias=False)

        # LSTM Layers
        self.lstm_sent = nn.LSTM(embed_dim, s_lstm_dim, bidirectional=True, batch_first=True)
    
    def forward(self, x, sent_lens, max_sent_len):
        
        # import pdb; pdb.set_trace()
        
        # max_doc_len, max_sent_len = doc_lens.max(), sent_lens.max()
        
        # Crop x and sent_lens to remove excess zeros # comment if using dynamic padding
        # x = x[:, :max_doc_len, :max_sent_len]
        # sent_lens = sent_lens[:, :max_doc_len]
        
        """Apply embedding layer"""
        # Get embedding for the sequences
        x_embed = self.embedding(x)  # (batch_size, max_doc_len, max_sent_len, embed_size)
        
        """Apply dropout"""
        # Apply dropout
        x_dropout = F.dropout(x_embed, p=self.p_dropout) # (batch_size, max_doc_len, max_sent_len, embed_size)
        
        """Flatten sentence lengths"""
        # Stack sentence lengths
        sent_lens_stacked = sent_lens.reshape(-1) # (batch_size * max_doc_len)
        # Set all zero length (pad-only) sequences to length 1, this is for compatibility with pack_padding_sequences
        sent_lens_stacked[sent_lens_stacked == 0] = 1 # (batch_size * max_doc_len)
        
        # import pdb; pdb.set_trace()

        # TODO: optimize with https://pytorch.org/docs/stable/generated/torch.nn.DataParallel.html#torch.nn.DataParallel
        # Reshape sequences to stack all utterances across all dialogues in the batch
        x_stacked = x_dropout.reshape(-1, x_dropout.shape[-2], x_dropout.shape[-1])  # (batch_size * max_doc_len, max_sent_len, embed_size)
        # Padding, packing and lstm forward pass # Reference: https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.PackedSequence.html
        # Pack

        # Separate?
        
        """Sentence level LSTM""" 

        # Apply embedding and dropout here?

        x_packed_sent = pack_padded_sequence(x_stacked, sent_lens_stacked.tolist(), batch_first=True, enforce_sorted=False)  #  Tuple -> [(sum(sent_lens_stacked), embed_size), (max_sent_len), (batch_size * max_doc_len), (batch_size * max_doc_len)]
        # apply lstm
        h_sent_packed, _ = self.lstm_sent(x_packed_sent) # Tuple -> [(sum(sent_lens_stacked), lstm_hidden_size*2), (max_sent_len,), (batch_size * max_doc_len), (batch_size * max_doc_len)]
        # Unpack <x><x><x>
        h_sent, _ = pad_packed_sequence(h_sent_packed, batch_first=True, total_length=max_sent_len)  # (batch_size * max_doc_len, max_sent_len, lstm_hidden_size*2)

        """Word Attention Layer"""
        # Get sentence length binary mask
        sent_mask = lengths_to_mask(sent_lens_stacked, max_len=max_sent_len) # (batch_size * max_doc_len, max_sent_len)
        
        # Stack all words over all sentences in batch
        h_sent_stacked = h_sent.reshape(-1, h_sent.shape[-1]) # (batch_size * max_doc_len * max_sent_len, lstm_hidden_size*2)
        # Compute word level attention weights via masked softmax
        
        alpha = self.word_att_2(self.word_att_1(h_sent_stacked)) # (batch_size * max_doc_len * max_sent_len, 1)
        
        alpha_squeezed = alpha.squeeze() # (batch_size * max_doc_len * sent_lens.max())
        
        alpha_reshaped = alpha_squeezed.reshape(-1, max_sent_len) # (batch_size * max_doc_len, max_sent_len)
        
        # Exponential for Masked softmax
        exp = torch.exp(alpha_reshaped) # (batch_size * max_doc_len, max_sent_len
        # Mask padding elements by setting to zero
        exp_masked = exp.masked_fill(~sent_mask, 0) # (batch_size * max_doc_len, max_sent_len)
        # Compute normalization factor
        exp_norm = exp_masked.sum(dim=1) # (batch_size * max_doc_len)
        exp_unsqueezed = exp_norm.unsqueeze(dim=1) # (batch_size * max_doc_len, 1)
        # Normalize
        word_att_weights = torch.divide(exp_masked, exp_unsqueezed).unsqueeze(dim=1) # (batch_size * max_doc_len, 1, max_sent_len)
        # Apply attention
        # Torch.matmul ignores first batch dimension and broadcasts the operation over it, In this case
        # the matmul is done for 2 matrices of shapes (1, max_sent_len) X (max_sent_len n_hidden)
        # returning a matrix of (1, n_hidden) which is further squeezed to a single (n_hidden) embedding for each
        # sentence in the batch

        h_att = torch.matmul(word_att_weights, h_sent).squeeze() # (batch_size * max_doc_len, n_hidden)

        return h_att

class LstmDocEncoder(nn.Module):
    
    def __init__(self, n_hidden=64, d_lstm_dim=32, p_dropout=0.2, n_class=2):
        super().__init__()

        self.p_dropout = p_dropout
        self.n_hidden = n_hidden
        self.d_lstm_dim = d_lstm_dim

        # Doc level lstm
        self.lstm_doc = nn.LSTM(self.n_hidden, d_lstm_dim, bidirectional=True, batch_first=True)
        
        # Pred layer
        self.pred_layer = nn.Linear(2 * d_lstm_dim, n_class)
    
    def forward(self, x, doc_lens, max_doc_len):

        """Dialog level lstm"""
        # Concat preds here for interactive model
        # s = tf.concat([s, pred_cause], 2) # Uncomment for P_cause and P_emotion

        # Padding, packing and lstm
        h_att_packed = pack_padded_sequence(x, doc_lens.tolist(), batch_first=True, enforce_sorted=False)
        h_doc_packed, _ = self.lstm_doc(h_att_packed)
        h_doc, _ = pad_packed_sequence(h_doc_packed, batch_first=True, total_length=max_doc_len)  # (batch_size, max_doc_len, lstm2_hidden_size*2)
        
        """Pred Layer"""
        h_doc_dropout = F.dropout(h_doc, p=self.p_dropout)
        h_out = self.pred_layer(h_doc_dropout) # (batch_size, max_doc_len, n_classes)

        return h_out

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

# TODO: Models for
# Emotion interactive classifier
# Cause interactive classifier
# Pair Classifier
