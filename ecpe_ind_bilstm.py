# encoding: utf-8
# @author: zxding
# email: d.z.x@qq.com

import numpy as np

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import sys, os, time

from utils.tf_funcs import get_weight_variable, att_var, biLSTM, batch_index
from utils.load_data_old import print_time, load_data, load_w2v, acc_prf

from absl import app, flags

FLAGS = flags.FLAGS
# >>>>>>>>>>>>>>>>>>>> For Model <<<<<<<<<<<<<<<<<<<< #
## embedding parameters ##
flags.DEFINE_string('w2v_file', 'data_combine/w2v_200.txt', 'embedding file')
flags.DEFINE_integer('embedding_dim', 200, 'dimension of word embedding')
flags.DEFINE_integer('embedding_dim_pos', 50, 'dimension of position embedding')
## input struct ##
flags.DEFINE_integer('max_sen_len', 30, 'max number of tokens per sentence')
flags.DEFINE_integer('max_doc_len', 75, 'max number of tokens per documents')
## model struct ##
flags.DEFINE_integer('n_hidden', 100, 'number of hidden unit')
flags.DEFINE_integer('n_class', 2, 'number of distinct class')

# >>>>>>>>>>>>>>>>>>>> For Data <<<<<<<<<<<<<<<<<<<< #
flags.DEFINE_string('log_file_name', '', 'name of log file')

# >>>>>>>>>>>>>>>>>>>> For Training <<<<<<<<<<<<<<<<<<<< #
flags.DEFINE_integer('training_iter', 15, 'number of train iter')
flags.DEFINE_string('scope', 'RNN', 'RNN scope')
# not easy to tune , a good posture of using data to train model is very important
flags.DEFINE_integer('batch_size', 32, 'number of example per batch')
flags.DEFINE_float('learning_rate', 0.005, 'learning rate')
flags.DEFINE_float('keep_prob1', 0.8, 'word embedding training dropout keep prob')
flags.DEFINE_float('keep_prob2', 1.0, 'softmax layer dropout keep prob')
flags.DEFINE_float('l2_reg', 0.00001, 'l2 regularization')
flags.DEFINE_float('cause', 1.000, 'lambda1')
flags.DEFINE_float('pos', 1.00, 'lambda2')

def print_training_info():
    print('\n\n>>>>>>>>>>>>>>>>>>>>TRAINING INFO:\n')
    print('batch-{}, lr-{}, kb1-{}, kb2-{}, l2_reg-{}'.format(
        FLAGS.batch_size,  FLAGS.learning_rate, FLAGS.keep_prob1, FLAGS.keep_prob2, FLAGS.l2_reg))
    print('training_iter-{}, scope-{}\n'.format(FLAGS.training_iter, FLAGS.scope))

def get_batch_data(x, sen_len, doc_len, keep_prob1, keep_prob2, y_position, y_cause, batch_size, test=False):
    for index in batch_index(len(y_cause), batch_size, test):
        feed_list = [x[index], sen_len[index], doc_len[index], keep_prob1, keep_prob2, y_position[index], y_cause[index]]
        yield feed_list, len(index)

def get_pair_data(file_name, doc_id, doc_len, y_pairs, pred_y_cause, pred_y_pos, x, sen_len, word_idx_rev):
    """Write predictions to file"""
    g = open(file_name, 'w')
    for i in range(len(doc_id)):
        g.write(doc_id[i]+' '+str(doc_len[i])+'\n')
        g.write(str(y_pairs[i])+'\n')
        for j in range(doc_len[i]):
            clause = ''
            for k in range(sen_len[i][j]):
                clause = clause + word_idx_rev[x[i][j][k]] + ' '
            g.write(str(j+1)+', '+str(pred_y_pos[i][j])+', '+str(pred_y_cause[i][j])+', '+clause+'\n')
    print('write {} done'.format(file_name))

# Placeholders
def build_model(word_embedding, x, sen_len, doc_len, keep_prob1, keep_prob2, RNN = biLSTM):
    """Build Tensorflow model computational graph
    Arguments:
        word_embedding: 
        x: Integer tensor of shape (batch_size, max_doc_len, max_sen_len)
        sen_len: Integer tensor of shape (batch_size, max_doc_len)
        doc_len: Integer tensor of shape (batch_size)
        keep_prob1: Float scalar variable
        keep_prob2: Float scalar variable
        RNN: function
    """

    x = tf.nn.embedding_lookup(word_embedding, x)
    inputs = tf.reshape(x, [-1, FLAGS.max_sen_len, FLAGS.embedding_dim])
    inputs = tf.nn.dropout(inputs, keep_prob=keep_prob1)
    sen_len = tf.reshape(sen_len, [-1])
    def get_s(inputs, name):
        with tf.name_scope('word_encode'):  
            inputs = RNN(inputs, sen_len, n_hidden=FLAGS.n_hidden, scope=FLAGS.scope+'word_layer' + name)
        with tf.name_scope('word_attention'):
            sh2 = 2 * FLAGS.n_hidden
            w1 = get_weight_variable('word_att_w1' + name, [sh2, sh2])
            b1 = get_weight_variable('word_att_b1' + name, [sh2])
            w2 = get_weight_variable('word_att_w2' + name, [sh2, 1])
            s = att_var(inputs,sen_len,w1,b1,w2)
        s = tf.reshape(s, [-1, FLAGS.max_doc_len, 2 * FLAGS.n_hidden])
        return s
    # Predict cause independently
    s = get_s(inputs, name='cause_word_encode')
    s = RNN(s, doc_len, n_hidden=FLAGS.n_hidden, scope=FLAGS.scope + 'cause_sentence_layer')
    with tf.name_scope('sequence_prediction'):
        s1 = tf.reshape(s, [-1, 2 * FLAGS.n_hidden])
        s1 = tf.nn.dropout(s1, keep_prob=keep_prob2)

        w_cause = get_weight_variable('softmax_w_cause', [2 * FLAGS.n_hidden, FLAGS.n_class])
        b_cause = get_weight_variable('softmax_b_cause', [FLAGS.n_class])
        pred_cause = tf.nn.softmax(tf.matmul(s1, w_cause) + b_cause)
        pred_cause = tf.reshape(pred_cause, [-1, FLAGS.max_doc_len, FLAGS.n_class])
    
    # Predict emotion independently
    s = get_s(inputs, name='pos_word_encode')
    # s = tf.concat([s, pred_cause], 2) # Uncomment for P_cause and P_emotion
    s = RNN(s, doc_len, n_hidden=FLAGS.n_hidden, scope=FLAGS.scope + 'pos_sentence_layer')
    with tf.name_scope('sequence_prediction'):
        s1 = tf.reshape(s, [-1, 2 * FLAGS.n_hidden])
        s1 = tf.nn.dropout(s1, keep_prob=keep_prob2)

        w_pos = get_weight_variable('softmax_w_pos', [2 * FLAGS.n_hidden, FLAGS.n_class])
        b_pos = get_weight_variable('softmax_b_pos', [FLAGS.n_class])
        pred_pos = tf.nn.softmax(tf.matmul(s1, w_pos) + b_pos)
        pred_pos = tf.reshape(pred_pos, [-1, FLAGS.max_doc_len, FLAGS.n_class])

    reg = tf.nn.l2_loss(w_cause) + tf.nn.l2_loss(b_cause)
    reg += tf.nn.l2_loss(w_pos) + tf.nn.l2_loss(b_pos)
    # return pred_cause, pred_pos, reg # For p_emotion
    return pred_pos, pred_cause, reg # P_emotion, P_Cause, Regularization

def run():

    # Scope -> Model name string: Create save dir if not exists
    save_dir = 'pair_data/{}/'.format(FLAGS.scope)
    if not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    # Initialize log file if defined
    if FLAGS.log_file_name:
        sys.stdout = open(save_dir + FLAGS.log_file_name, 'w')

    # Print current time
    print_time()

    # Tensorflow boilerplate code
    tf.compat.v1.reset_default_graph()

    # Load word embeddings
    word_idx_rev, word_id_mapping, word_embedding, pos_embedding = load_w2v(FLAGS.embedding_dim, FLAGS.embedding_dim_pos, 'data_combine/clause_keywords.csv', FLAGS.w2v_file)
    word_embedding = tf.constant(word_embedding, dtype=tf.float32, name='word_embedding')
    pos_embedding = tf.constant(pos_embedding, dtype=tf.float32, name='pos_embedding')

    ### Build Model ###
    print('build model...')

    # Placeholders
    x = tf.placeholder(tf.int32, [None, FLAGS.max_doc_len, FLAGS.max_sen_len])
    sen_len = tf.placeholder(tf.int32, [None, FLAGS.max_doc_len])
    doc_len = tf.placeholder(tf.int32, [None])
    keep_prob1 = tf.placeholder(tf.float32)
    keep_prob2 = tf.placeholder(tf.float32)
    y_position = tf.placeholder(tf.float32, [None, FLAGS.max_doc_len, FLAGS.n_class])
    y_cause = tf.placeholder(tf.float32, [None, FLAGS.max_doc_len, FLAGS.n_class])

    # Collect placeholders
    placeholders = [x, sen_len, doc_len, keep_prob1, keep_prob2, y_position, y_cause]

    # Build model and get pred varibles
    pred_pos, pred_cause, reg = build_model(word_embedding, x, sen_len, doc_len, keep_prob1, keep_prob2, y_position, y_cause)
    
    # Sum of all document lengths in mini-batch
    valid_num = tf.cast(tf.reduce_sum(doc_len), dtype=tf.float32)

    # Cross entropy loss for pos
    loss_pos = - tf.reduce_sum(y_position * tf.log(pred_pos)) / valid_num
    
    # Cross entropy loss for cause
    loss_cause = - tf.reduce_sum(y_cause * tf.log(pred_cause)) / valid_num

    # Final regularized loss
    loss_op = loss_cause * FLAGS.cause + loss_pos * FLAGS.pos + reg * FLAGS.l2_reg

    # Init optimizer
    optimizer = tf.train.AdamOptimizer(learning_rate=FLAGS.learning_rate).minimize(loss_op)
    
    # Get targets and preds
    true_y_cause_op = tf.argmax(y_cause, 2)
    pred_y_cause_op = tf.argmax(pred_cause, 2)
    true_y_pos_op = tf.argmax(y_position, 2)
    pred_y_pos_op = tf.argmax(pred_pos, 2)
    
    # Stdout
    print('build model done!\n')

    ######
    
    # Stdout
    print_training_info()

    # Initialize tensorflow config
    tf_config = tf.ConfigProto()  
    tf_config.gpu_options.allow_growth = True

    # Set session and start training loop
    with tf.Session(config=tf_config) as sess:

        # Initialize metrics lists
        acc_cause_list, p_cause_list, r_cause_list, f1_cause_list = [], [], [], []
        acc_pos_list, p_pos_list, r_pos_list, f1_pos_list = [], [], [], []
        
        # Iterate over each cross validation fold
        for fold in range(1,11):

            # Reinitialize model and global variables
            sess.run(tf.global_variables_initializer())
            
            # Stdout
            print('############# fold {} begin ###############'.format(fold))
            
            # Load data for ith fold
            train_file_name = 'fold{}_train.txt'.format(fold)
            test_file_name = 'fold{}_test.txt'.format(fold)
            tr_doc_id, tr_y_position, tr_y_cause, tr_y_pairs, tr_x, tr_sen_len, tr_doc_len = load_data('data_combine/'+train_file_name, word_id_mapping, FLAGS.max_doc_len, FLAGS.max_sen_len)
            te_doc_id, te_y_position, te_y_cause, te_y_pairs, te_x, te_sen_len, te_doc_len = load_data('data_combine/'+test_file_name, word_id_mapping, FLAGS.max_doc_len, FLAGS.max_sen_len)

            # Initialize Max Metrics for this fold
            max_f1_cause, max_f1_pos, max_f1_avg = [-1.] * 3
            
            # Stdout
            print('train docs: {}    test docs: {}'.format(len(tr_x), len(te_x)))

            # Loop for number of training iterations per fold
            for i in range(FLAGS.training_iter):

                # Set start time
                start_time, step = time.time(), 1

                # Training loop over minibatch
                for train, _ in get_batch_data(tr_x, tr_sen_len, tr_doc_len, FLAGS.keep_prob1, FLAGS.keep_prob2, tr_y_position, tr_y_cause, FLAGS.batch_size):
                    
                    # TRAIN STEP
                    _, loss, pred_y_cause, true_y_cause, pred_y_pos, true_y_pos, doc_len_batch = sess.run([optimizer, loss_op, pred_y_cause_op, true_y_cause_op, pred_y_pos_op, true_y_pos_op, doc_len], feed_dict=dict(zip(placeholders, train)))

                    # For every 10th training step, print metrics
                    if step % 10 == 0:
                        print('step {}: train loss {:.4f} '.format(step, loss))
                        acc, p, r, f1 = acc_prf(pred_y_cause, true_y_cause, doc_len_batch)
                        print('cause_predict: train acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(acc, p, r, f1 ))
                        acc, p, r, f1 = acc_prf(pred_y_pos, true_y_pos, doc_len_batch)
                        print('position_predict: train acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(acc, p, r, f1 ))
                    
                    # Increment step
                    step = step + 1

                # Testing step for ith iteration over jth fold
                test = [te_x, te_sen_len, te_doc_len, 1., 1., te_y_position, te_y_cause]
                # TEST INFERENCE
                loss, pred_y_cause, true_y_cause, pred_y_pos, true_y_pos, doc_len_batch = sess.run([loss_op, pred_y_cause_op, true_y_cause_op, pred_y_pos_op, true_y_pos_op, doc_len], feed_dict=dict(zip(placeholders, test)))
                print('\nepoch {}: test loss {:.4f} cost time: {:.1f}s\n'.format(i, loss, time.time()-start_time))

                # Calculate Cause pred metrics, if avg f1 is best over all iterations over this fold, we set it max one along with acc, p and r
                acc, p, r, f1 = acc_prf(pred_y_cause, true_y_cause, doc_len_batch)
                result_avg_cause = [acc, p, r, f1]
                if f1 > max_f1_cause:
                    max_acc_cause, max_p_cause, max_r_cause, max_f1_cause = acc, p, r, f1
                print('cause_predict: test acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(acc, p, r, f1 ))
                print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(max_acc_cause, max_p_cause, max_r_cause, max_f1_cause))

                # Calculate Position pred metrics, if avg f1 is best over all iterations over this fold, we set it max one along with acc, p and r
                acc, p, r, f1 = acc_prf(pred_y_pos, true_y_pos, doc_len_batch)
                result_avg_pos = [acc, p, r, f1]
                if f1 > max_f1_pos:
                    max_acc_pos, max_p_pos, max_r_pos, max_f1_pos = acc, p, r, f1
                print('position_predict: test acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(acc, p, r, f1 ))
                print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(max_acc_pos, max_p_pos, max_r_pos, max_f1_pos))

                # If average of f1 over pos and cause is max so far
                if (result_avg_cause[-1]+result_avg_pos[-1])/2. > max_f1_avg:

                    # set it as max one 
                    max_f1_avg = (result_avg_cause[-1]+result_avg_pos[-1])/2.
                    result_avg_cause_max = result_avg_cause
                    result_avg_pos_max = result_avg_pos

                    # and set test preds and those corresponding to max 
                    te_pred_y_cause, te_pred_y_pos = pred_y_cause, pred_y_pos

                    # Run inference over train set using current best model and save train predictions
                    tr_pred_y_cause, tr_pred_y_pos = [], []
                    for train, _ in get_batch_data(tr_x, tr_sen_len, tr_doc_len, 1., 1., tr_y_position, tr_y_cause, 200, test=True):
                        # TRAIN INFERENCE
                        pred_y_cause, pred_y_pos = sess.run([pred_y_cause_op, pred_y_pos_op], feed_dict=dict(zip(placeholders, train)))
                        tr_pred_y_cause.extend(list(pred_y_cause))
                        tr_pred_y_pos.extend(list(pred_y_pos))
                
                # Print Average max metrics
                print('Average max cause: max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}'.format(result_avg_cause_max[0], result_avg_cause_max[1], result_avg_cause_max[2], result_avg_cause_max[3]))
                print('Average max pos: max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(result_avg_pos_max[0], result_avg_pos_max[1], result_avg_pos_max[2], result_avg_pos_max[3]))

            # Write train and test predictions to file
            get_pair_data(save_dir + test_file_name, te_doc_id, te_doc_len, te_y_pairs, te_pred_y_cause, te_pred_y_pos, te_x, te_sen_len, word_idx_rev)
            get_pair_data(save_dir + train_file_name, tr_doc_id, tr_doc_len, tr_y_pairs, tr_pred_y_cause, tr_pred_y_pos, tr_x, tr_sen_len, word_idx_rev)
            
            ## Stdout
            print('Optimization Finished!\n')
            print('############# fold {} end ###############'.format(fold))
            
            # Append metrics of fold to results, we retain metrics of best performing iteration over the fold
            acc_cause_list.append(result_avg_cause_max[0])
            p_cause_list.append(result_avg_cause_max[1])
            r_cause_list.append(result_avg_cause_max[2])
            f1_cause_list.append(result_avg_cause_max[3])
            acc_pos_list.append(result_avg_pos_max[0])
            p_pos_list.append(result_avg_pos_max[1])
            r_pos_list.append(result_avg_pos_max[2])
            f1_pos_list.append(result_avg_pos_max[3])
        
        # Stdout of best metrics over each fold
        print_training_info()
        all_results = [acc_cause_list, p_cause_list, r_cause_list, f1_cause_list, acc_pos_list, p_pos_list, r_pos_list, f1_pos_list]
        acc_cause, p_cause, r_cause, f1_cause, acc_pos, p_pos, r_pos, f1_pos = map(lambda x: np.array(x).mean(), all_results)
        print('\ncause_predict: test f1 in 10 fold: {}'.format(np.array(f1_cause_list).reshape(-1,1)))
        print('average : acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}\n'.format(acc_cause, p_cause, r_cause, f1_cause))
        print('position_predict: test f1 in 10 fold: {}'.format(np.array(f1_pos_list).reshape(-1,1)))
        print('average : acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}\n'.format(acc_pos, p_pos, r_pos, f1_pos))
        print_time()
     
def main(_):
    # FLAGS.log_file_name = 'step1.log'

    FLAGS.scope='Ind_BiLSTM_1'
    run()

    FLAGS.scope='Ind_BiLSTM_2'
    run()

if __name__ == '__main__':
    app.run(main)