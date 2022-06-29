import numpy as np

# TODO: Negative sampling
# TODO: Pass in X as input
def get_pair_features_dqan(docs, word2id, max_doc_len=30, max_sen_len=45, oov_token='OOV'):
    """Get positive and negative samples for logistic regression model for DQAN Paper: https://arxiv.org/pdf/2104.07221.pdf"""

    pair_id, y, x, sen_len = [], [], [], []
    
    pair, doc_lens, related_dis1, related_dis2 = [], [], [], []
    
    for doc in docs:

        # Get document id and emotion cause pairs
        doc_id = doc['doc_id']
        pairs = doc['pairs']

        doc_len = min(len(doc['sentences']), max_doc_len)

        # Generate unique id for all pairs
        pair_id_all = [doc_id*10000+p[0]*100+p[1] for p in pairs]
        
        # Get indexes of emotion and cause sentences
        pos_list, cause_list = zip(*doc['pairs'])
        pos_list, cause_list = list(set(pos_list)), list(set(cause_list))
        pos_list = [pos for pos in pos_list if pos <= max_doc_len]
        cause_list = [cause for cause in cause_list if cause <= max_doc_len]

        # Data containers
        sen_len_tmp = np.zeros(shape=max_doc_len, dtype=np.int32)
        x_tmp = np.zeros(shape=(max_doc_len, max_sen_len), dtype=np.int32)

        # Iterate over sentences
        for i, sent in enumerate(doc['sentences']):

            # Max document length cutoff
            if i >= max_doc_len:
                break

            sen_len_tmp[i] = min(len(sent['tokens']), max_sen_len)

            # Iterate over words
            for j, word in enumerate(sent['tokens']):
                
                # if maximum sentence length is exceeded, truncate remaining
                if j >= max_sen_len:
                    break
                    
                # add word index to sentence feature vector
                if word in word2id:
                    x_tmp[i][j] = int(word2id[word])
                else:
                    x_tmp[i][j] = int(word2id[oov_token])

        # Iterate over all pairs of cause and pos
        for i in pos_list:
            for j in cause_list:
                # generate a pair id

                pair_id_cur = doc_id*10000+i*100+j

                # Add to list of ids
                pair_id.append(pair_id_cur)

                # Get true label
                y.append([0,1] if pair_id_cur in pair_id_all else [1,0])

                """Diff"""

                # Get feature for entire doc
                x.append(x_tmp)

                # Get entire doc len
                doc_lens.append(doc_len)

                # Get pair ids
                pair.append([i-1, j-1])

                # get lengths for all sentences
                sen_len.append(sen_len_tmp)
                
                # Instead of distance between cause and pos
                # we take the distance from pos and cause to each sentence in document
                # as a feature, this allows to use entire document information
                entity1, entity2 = i-1, j-1
                pos1, pos2 = [], []
                for a in range(max_doc_len):
                    pos1.append(a - entity1 + 100)
                    pos2.append(a - entity2 + 100)
                related_dis1.append(pos1)
                related_dis2.append(pos2)

     # Cast to numpy array
    y, x, pair, sen_len, doc_lens, related_dis1, related_dis2 = map(np.array, [y, x, pair, sen_len, doc_lens, related_dis1, related_dis2])
    
    # Print output shapes
    for var in ['y', 'x', 'pair', 'sen_len', 'doc_lens', 'related_dis1', 'related_dis2']:
        print('{}.shape {}'.format( var, eval(var).shape ))
    print('(y-negative, y-positive): {}'.format(y.sum(axis=0)))
    print('load data done!\n')
    return pair_id, y, x, pair, sen_len, doc_lens, related_dis1, related_dis2

