import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import gen_pos_embedding
from models.components import LstmSentEncoder

# TODO: Build loss
# TODO: Test on real data
# TODO: Add init
# TODO: Test training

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
        
        """
        # Model

        # Word and pos embedding
        word_embedding = nn.Embedding(num_embeddings=n_vocab, embedding_dim=embed_dim)
        pos_embedding = nn.Embedding(num_embeddings=50, embedding_dim=pos_embed_dim)

        # sentence level fcn
        fcn_sent = nn.Linear(embed_dim, n_hidden, bias=True, )

        # multi head attention layer
        mha_layer = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_head, batch_first=True)

        # Attention weightes
        word_att_1 = nn.Linear(n_hidden, n_hidden, bias=True)
        word_att_2 = nn.Linear(n_hidden, 1, bias=False)

        # Batch norm layer
        batch_norm = nn.BatchNorm1d(d_model)

        # out fcn
        out_layer = nn.Linear(2*d_model, n_class, bias=True)
        
        """
        
    def forward(self, x, sent_lens, doc_lens, pair, dis1, dis2):
        
        # For now using same pos embedding functon for both dis
        dis1 = pos_embedding(related_dis_1)
        dis2 = pos_embedding(related_dis_2)
        
        ### Inputs: x, doc_lens, sent_lens, pair###

        ### Prep, Embed, Sent Encoding ###

        # x > (batch_size, max_doc_len, max_sent_len)

        batch_size, max_doc_len, max_sent_len = x.shape[0], x.shape[1], x.shape[2]

        # Mask for multi head attention layer
        doc_mask = lengths_to_mask(doc_lens)
        doc_mask = ~doc_mask

        # Reshape sequences to stack all utterances across all dialogues in the batch
        x_stacked = x.reshape(-1, max_sent_len)  # (batch_size * max_doc_len, max_sent_len)
        sent_lens_stacked = sent_lens.reshape(-1) # (batch_size * max_doc_len)

        # Set all zero length (pad-only) sequences to length 1, this is for compatibility with pack_padding_sequences
        sent_lens_stacked[sent_lens_stacked == 0] = 1

        # Get embedding for the sequences
        x_embed = word_embedding(x_stacked)  # (batch_size * max_dialog_len, max_sentence_len, embed_size)

        # apply dropout
        x_dropout_sent = F.dropout(x_embed, p=keep_prob_1)

        # Sentence level fcn
        h_sent = fcn_sent(x_dropout_sent)

        ### Attention layer ###

        # Stack all words over all sentences in batch
        h_sent_stacked = h_sent.reshape(-1, n_hidden)
        alpha = word_att_2(word_att_1(h_sent_stacked))
        alpha_reshaped = alpha.reshape(-1, max_sent_len)

        # Masked softmax to get attention weights
        sent_mask = lengths_to_mask(sent_lens_stacked) # (batch_size * max_doc_len, max_sent_len)
        exp = torch.exp(alpha_reshaped) # (batch_size * max_doc_len, max_sent_len)
        exp_masked = exp.masked_fill(~sent_mask, 0) # (batch_size * max_doc_len, max_sent_len)
        exp_norm = exp_masked.sum(dim=1).unsqueeze(dim=1) # (batch_size * max_doc_len, 1)
        word_att_weights = torch.divide(exp_masked, exp_norm).unsqueeze(dim=1) # (batch_size * max_doc_len, 1, max_sent_len)

        ### Apply attention ###
        # Torch.matmul ignores first batch dimension and broadcasts the operation over it, In this case
        # the matmul is done for 2 matrices of shapes (1, max_sent_len) X (max_sent_len n_hidden)
        # returning a matrix of (1, n_hidden) which is further squeezed to a single (n_hidden) embedding for each
        # sentence in the batch
        h_att = torch.matmul(word_att_weights, h_sent).squeeze() # (batch_size * max_doc_len, n_hidden)

        h_att_reshaped = h_att.reshape(-1, max_doc_len, n_hidden) # (batch_size, max_doc_len, n_hidden)

        # Concat both distances with encoding over last dim
        h_concat = torch.concat((h_att_reshaped, dis1, dis2), axis=-1)

        ### Multi head attention ###

        # Sample: Apply multi head attention
        # https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
        # h_mha, h_mha_weights = mha_layer(query=h_concat, key=h_concat, value=h_concat, key_padding_mask=doc_mask)

        # Currently assuming only single target document pair per batch

        # pair shape => (batch_size, 2)
        # Each number is index of clause in document with max value of max_doc_len

        emotion_index = pair[:, 0] # Emotion index contains a clause index for each element in batch
        cause_index = pair[:, 1] # Cause index contains a clause index for each element in batch

        batch_index = torch.arange(0, batch_size, dtype=torch.int64) # Generate list from 0 to batch_size-1

        emotion_indices = torch.stack((batch_index, emotion_index), axis=1) # List of 2d indices 
        cause_indices = torch.stack((batch_index, cause_index), axis=1) # List of 2d indices

        emotion_clause = h_concat[list(emotion_indices.T)] # Same effect as tensorflow gather_nd, we index into h_concat via indices
        cause_clause = h_concat[list(cause_indices.T)] # Same effect as tensorflow gather_nd, we index into h_concat via indices # (batch_size, d_model)

        emotion_clause_reshaped = emotion_clause.reshape(-1, 1, d_model) # (batch_size, 1, d_model)
        cause_clause_reshaped = cause_clause.reshape(-1, 1, d_model) # (batch_size, 1, d_model)

        # Apply mha layer
        emotion_output, emotion_weight = mha_layer(query=emotion_clause_reshaped, key=h_concat, value=h_concat, key_padding_mask=doc_mask) # (batch_size, 1, d_model)
        cause_output, cause_weight = mha_layer(query=cause_clause_reshaped, key=h_concat, value=h_concat, key_padding_mask=doc_mask) # (batch_size, 1, d_model)

        # Batch normalization
        emotion_output = batch_norm(emotion_output.squeeze()) # (batch_size, d_model)
        cause_output = batch_norm(cause_output.squeeze()) # (batch_size, d_model)

        ### Final Layer ###
        output_concat = torch.concat((emotion_output, cause_output), axis=-1) # (batch_size, 2*d_model)
        output_dropout = F.dropout(output_concat, p=keep_prob_2)
        pred_prob = out_layer(output_dropout)

        return pred_prob
    
    def loss(self, x, sent_lens, doc_lens, pair, dis1, dis2, y_pair):
        h_out = self.forward(x, sent_lens, dists)
        h_softmax = F.softmax(h_out, dim=1)
        
        # Softmax
        # pred = F.softmax(pred_prob, dim=-1)
        
        loss = F.binary_cross_entropy(h_softmax.float(), y.float(), reduction='mean')
        return loss
    
    def predict(self, x, sent_lens, doc_lens, pair, dis1, dis2):
        h_out = self.forward(x, sent_lens, dists)
        pred = torch.argmax(h_out, dim=-1)
        return pred