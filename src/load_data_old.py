import numpy as np


def load_data(input_file, word_idx, max_doc_len = 75, max_sen_len = 45):
    print('load data_file: {}'.format(input_file))
    y_position, y_cause, y_pairs, x, sen_len, doc_len = [], [], [], [], [], []
    doc_id = []
    
    n_cut = 0
    inputFile = open(input_file, 'r', encoding='UTF-8')
    while True:
        line = inputFile.readline()
        if line == '': break
        line = line.strip().split()
        doc_id.append(line[0])
        d_len = int(line[1])
        pairs = eval('[' + inputFile.readline().strip() + ']')
        doc_len.append(d_len)
        y_pairs.append(pairs)
        pos, cause = zip(*pairs)
        y_po, y_ca, sen_len_tmp, x_tmp = np.zeros((max_doc_len, 2)), np.zeros((max_doc_len, 2)), np.zeros(max_doc_len,dtype=np.int32), np.zeros((max_doc_len, max_sen_len),dtype=np.int32)
        for i in range(d_len):
            y_po[i][int(i+1 in pos)]=1
            y_ca[i][int(i+1 in cause)]=1
            words = inputFile.readline().strip().split(',')[-1]
            sen_len_tmp[i] = min(len(words.split()), max_sen_len)
            for j, word in enumerate(words.split()):
                if j >= max_sen_len:
                    n_cut += 1
                    break
                x_tmp[i][j] = int(word_idx[word])
        
        y_position.append(y_po)
        y_cause.append(y_ca)
        x.append(x_tmp)
        sen_len.append(sen_len_tmp)
    
    y_position, y_cause, x, sen_len, doc_len = map(np.array, [y_position, y_cause, x, sen_len, doc_len])
    for var in ['y_position', 'y_cause', 'x', 'sen_len', 'doc_len']:
        print('{}.shape {}'.format( var, eval(var).shape ))
    print('n_cut {}'.format(n_cut))
    print('load data done!\n')
    
    
    return doc_id, y_position, y_cause, y_pairs, x, sen_len, doc_len

def load_data_2nd_step(input_file, word_idx, max_doc_len = 75, max_sen_len = 45):
    print('load data_file: {}'.format(input_file))
    pair_id_all, pair_id, y, x, sen_len, distance = [], [], [], [], [], []
    
    n_cut = 0
    inputFile = open(input_file, 'r', encoding='UTF-8')
    while True:
        line = inputFile.readline()
        if line == '': break
        line = line.strip().split()
        doc_id = int(line[0])
        d_len = int(line[1])
        pairs = eval(inputFile.readline().strip())
        pair_id_all.extend([doc_id*10000+p[0]*100+p[1] for p in pairs])
        sen_len_tmp, x_tmp = np.zeros(max_doc_len,dtype=np.int32), np.zeros((max_doc_len, max_sen_len),dtype=np.int32)
        pos_list, cause_list = [], []
        for i in range(d_len):
            line = inputFile.readline().strip().split(',')
            if int(line[1].strip())>0:
                pos_list.append(i+1)
            if int(line[2].strip())>0:
                cause_list.append(i+1)
            words = line[-1]
            sen_len_tmp[i] = min(len(words.split()), max_sen_len)
            for j, word in enumerate(words.split()):
                if j >= max_sen_len:
                    n_cut += 1
                    break
                x_tmp[i][j] = int(word_idx[word])
        for i in pos_list:
            for j in cause_list:
                pair_id_cur = doc_id*10000+i*100+j
                pair_id.append(pair_id_cur)
                y.append([0,1] if pair_id_cur in pair_id_all else [1,0])
                x.append([x_tmp[i-1],x_tmp[j-1]])
                sen_len.append([sen_len_tmp[i-1], sen_len_tmp[j-1]])
                distance.append(j-i+100)
    y, x, sen_len, distance = map(np.array, [y, x, sen_len, distance])
    for var in ['y', 'x', 'sen_len', 'distance']:
        print('{}.shape {}'.format( var, eval(var).shape ))
    print('n_cut {}, (y-negative, y-positive): {}'.format(n_cut, y.sum(axis=0)))
    print('load data done!\n')
    return pair_id_all, pair_id, y, x, sen_len, distance

def load_data_2nd_step_new(input_file, word_idx, max_doc_len = 75, max_sen_len = 45):
    print('load data_file: {}'.format(input_file))
    pair_id_all, pair_id, y, x, pair, sen_len, doc_len, related_dis1, related_dis2 = [], [], [], [], [], [], [], [], []
    
    n_cut = 0
    inputFile = open(input_file, 'r', encoding='UTF-8')
    while True:
        line = inputFile.readline()
        if line == '': break
        line = line.strip().split()
        doc_id = int(line[0])
        d_len = int(line[1])
        pairs = eval(inputFile.readline().strip())
        pair_id_all.extend([doc_id*10000+p[0]*100+p[1] for p in pairs])
        sen_len_tmp, x_tmp = np.zeros(max_doc_len,dtype=np.int32), np.zeros((max_doc_len, max_sen_len),dtype=np.int32)
        pos_list, cause_list = [], []
        
        for i in range(d_len):
            line = inputFile.readline().strip().split(',')
            
            if int(line[1].strip())>0:
                pos_list.append(i+1)
            
            if int(line[2].strip())>0:
                cause_list.append(i+1)
            words = line[-1]
            sen_len_tmp[i] = min(len(words.split()), max_sen_len)
            for j, word in enumerate(words.split()):
                if j >= max_sen_len:
                    n_cut += 1
                    break
                x_tmp[i][j] = int(word_idx[word])
        for i in pos_list:
            for j in cause_list:
                pair_id_cur = doc_id*10000+i*100+j
                pair_id.append(pair_id_cur)
                y.append([0,1] if pair_id_cur in pair_id_all else [1,0])
                x.append(x_tmp)
                doc_len.append(d_len)
                pair.append([i-1, j-1])
                sen_len.append(sen_len_tmp)
                
                entity1, entity2 = i-1, j-1
                pos1, pos2 = [], []
                for a in range(max_doc_len):
                    pos1.append(a - entity1 + 100)
                    pos2.append(a - entity2 + 100)
                related_dis1.append(pos1)
                related_dis2.append(pos2)

    y, x, pair, sen_len, doc_len, related_dis1, related_dis2 = map(np.array, [y, x, pair, sen_len, doc_len, related_dis1, related_dis2])
    for var in ['y', 'x', 'sen_len', 'doc_len']:
        print('{}.shape {}'.format( var, eval(var).shape ))
    print('n_cut {}, (y-negative, y-positive): {}'.format(n_cut, y.sum(axis=0)))
    print('load data done!\n')
    return pair_id_all, pair_id, y, x, pair, sen_len, doc_len, related_dis1, related_dis2
