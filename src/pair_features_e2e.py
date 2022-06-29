import numpy as np

# TODO: Dynamic Padding
def get_pair_features_e2e(docs, max_doc_len=30):
    """ Parse input documents and extract pairs-wise features from sentences for E2E paper: https://aaditya-singh.github.io/data/ECPE.pdf
    
    Arguments:
        docs (list[dict]):
            list of dictionaries where each element of the list corresponds to one document
            
        max_doc_len (int):
            maximum number of sentences in each documents to consider, longer documents are truncated

    Returns:
        y_pair (numpy.ndarray):
            Array of shape (len(docs), max_doc_len * max_doc_len, 2) 
            specifies whether given sentence pair has a emotion-cause relationship
            
        distance (numpy.ndarray):
            Array of shape (len(docs), max_doc_len * max_doc_len) 
            distance between sentence pairs, values range from 90 to 110, and is 0 for non-existent sentence pair

    """
    
    y_pair, distance = [], []
    
    for doc in docs:
        
        # Get document id and emotion cause pairs
        doc_id = doc['doc_id']
        pairs = doc['pairs']

        doc_len = min(len(doc['sentences']), max_doc_len)

        # Generate unique id for all pairs
        pair_id_all = [doc_id*10000+p[0]*100+p[1] for p in pairs]
        
        # Data containers
        y_pair_tmp = np.zeros(shape=(max_doc_len * max_doc_len, 2))
        distance_tmp = np.zeros(shape=(max_doc_len * max_doc_len, ))

        for i in range(doc_len):
            for j in range(doc_len):
                # get pair id to match with true ids
                pair_id_curr = doc_id*10000+(i+1)*100+(j+1)
                
                # Check whether i, j clauses are emotion cause pairs
                y_pair_tmp[i*max_doc_len+j][int(pair_id_curr in pair_id_all)] = 1
                
                # Find the distance between the clauses, and use the same embedding beyond 10 clauses
                distance_tmp[i*max_doc_len+j] = min(max(j-i+100, 90), 110)

        y_pair.append(y_pair_tmp)
        distance.append(distance_tmp)

    y_pair, distance = map(np.array, [y_pair, distance])

    for var in ['y_pair', 'distance']:
        print('{}.shape {}'.format( var, eval(var).shape ))
        
    return y_pair, distance