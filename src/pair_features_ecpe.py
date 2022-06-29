import numpy as np

# TODO: Negative sampling
# TODO: Pass in X as input
def get_pair_features_ecpe(docs, word2id, max_doc_len=30, max_sen_len=45, oov_token='OOV'):
    """Get positive and negative samples for logistic regression model of ECPE Paper: https://aaditya-singh.github.io/data/ECPE.pdf"""

    pair_id, y, x, sen_len, distance = [], [], [], [], []
    
    for doc in docs:

        # Get document id and emotion cause pairs
        doc_id = doc['doc_id']
        pairs = doc['pairs']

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

                # Get feature pair for sentences
                x.append([x_tmp[i-1], x_tmp[j-1]])
                
                # Get sentence lengths of pair
                sen_len.append([sen_len_tmp[i-1], sen_len_tmp[j-1]])

                # Get distance
                distance.append(j-i+100)

    # Cast to numpy array
    y, x, sen_len, distance = map(np.array, [y, x, sen_len, distance])

    # Print output shapes
    for var in ['y', 'x', 'sen_len', 'distance']:
        print('{}.shape {}'.format( var, eval(var).shape ))
    print('(y-negative, y-positive): {}'.format(y.sum(axis=0)))
    print('load data done!\n')
    
    # Output
    return pair_id, y, x, sen_len, distance
