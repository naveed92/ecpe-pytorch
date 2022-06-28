import numpy as np

def load_data_2nd_step_new(input_file, word_idx, max_doc_len=30, max_sen_len=45):
    """Get positive and negative samples for logistic regression model: DQAN Paper"""

    print('load data_file: {}'.format(input_file))
    pair_id_all, pair_id, y, x, sen_len = [], [], [], [], []
    
    pair, doc_len, related_dis1, related_dis2 = [], [], [], [], []
    
    n_cut = 0

    inputFile = open(input_file, 'r', encoding='UTF-8')
    while True:
        line = inputFile.readline()
        if line == '': break
        line = line.strip().split()
        doc_id = int(line[0])
        d_len = int(line[1])
        pairs = eval(inputFile.readline().strip())

        # get pair ids
        pair_id_all.extend([doc_id*10000+p[0]*100+p[1] for p in pairs])

        sen_len_tmp = np.zeros(max_doc_len,dtype=np.int32) 
        x_tmp = np.zeros((max_doc_len, max_sen_len),dtype=np.int32)
 
        pos_list, cause_list = [], []

        for i in range(d_len):

            # Split input
            line = inputFile.readline().strip().split(',')
            
            # Check emotion label
            if int(line[1].strip())>0:
                pos_list.append(i+1)
            
            # Check cause phrase
            if int(line[2].strip())>0:
                cause_list.append(i+1)
            
            # TODO: fix for english
            words = line[-1]

            # Get sentence length
            sen_len_tmp[i] = min(len(words.split()), max_sen_len)

            # Get X feature
            for j, word in enumerate(words.split()):
                if j >= max_sen_len:
                    n_cut += 1
                    break
                x_tmp[i][j] = int(word_idx[word])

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
                doc_len.append(d_len)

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
    y, x, pair, sen_len, doc_len, related_dis1, related_dis2 = map(np.array, [y, x, pair, sen_len, doc_len, related_dis1, related_dis2])
    
    # Print output shapes
    for var in ['y', 'x', 'sen_len', 'doc_len']:
        print('{}.shape {}'.format( var, eval(var).shape ))
    print('n_cut {}, (y-negative, y-positive): {}'.format(n_cut, y.sum(axis=0)))
    print('load data done!\n')
    return pair_id_all, pair_id, y, x, pair, sen_len, doc_len, related_dis1, related_dis2

