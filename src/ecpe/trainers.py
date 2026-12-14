import time
import torch
import numpy as np

from src.metrics import compute_metrics, pair_evaluation

class BaseTrainer():
    
    def __init__(self, model, criterion, optimizer, device):
        
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device

    def infer_step(self, loader):
        """Given a model and dataloader, perform inference on all data in the dataloader"""
        with torch.no_grad():
            self.model.eval()
            output = []
            for batch in loader:
                batch = [e.to(self.device) for e in batch]
                x, _, sen_lens, doc_lens  = batch
                out = self.model(x, sen_lens, doc_lens)
                pred = self.model.predict(out)
                output.extend(list(pred.cpu().numpy()))
        output = np.array(output)
        return output

    def test_step(self, loader):

        y_true = []
        y_pred = []
        losses = [] # done
        all_doc_lens = []
        total_samples = 0

        with torch.no_grad():
            self.model.eval()

            for i, batch in enumerate(loader):

                batch = [x.to(self.device) for x in batch]

                x, y, sen_lens, doc_lens = batch

                # Forward pass on test data
                out = self.model(x, sen_lens, doc_lens)

                # Calculate test loss
                loss = self.criterion(out, sen_lens, doc_lens, y)

                # Predict on test data
                pred = self.model.predict(out)

                y_true.append(y)
                y_pred.append(pred)
                all_doc_lens.append(doc_lens)

                n = len(batch[0])
                losses.append(float(loss) * n)
                total_samples += n

        # loss = sum(losses) / total_samples
        loss = sum(losses)
        
        y_true = torch.concat(y_true)
        y_pred = torch.concat(y_pred)
        doc_lens = torch.concat(all_doc_lens)

        # Compute test metrics
        targets = torch.argmax(y_true, dim=-1)
        acc, p, r, f1 = compute_metrics(targets, y_pred, doc_len=doc_lens, mask=True)
        result = [acc, p, r, f1]

        return loss, y_pred, result

    def train_step(self, loader):
        
        # Training loop over minibatch
        losses = []
        total_samples = 0
        
        for j, batch in enumerate(loader):
            self.model.train()
            batch = [x.to(self.device) for x in batch]
            
            x, y, sen_lens, doc_lens  = batch
            out = self.model(x, sen_lens, doc_lens)
            loss = self.criterion(out, sen_lens, doc_lens, y)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            n = len(batch[0])
            
            losses.append(float(loss) * n)
            total_samples += n
            
        # loss = sum(losses) / total_samples
        loss = sum(losses)

        return loss
    
    def update_best(self, train_loader, te_pred, curr_epoch, curr_result):

        f1 = curr_result[-1]
        max_f1 = self.best_result[-1]

        if f1 > max_f1:
            self.best_result = curr_result
            self.best_epoch = curr_epoch

            # Get predictions of best model
            self.te_pred_best = te_pred.cpu().numpy()
            self.tr_pred_best = self.infer_step(train_loader)

    def fit(self, train_loader, test_loader, iters=20, seed=123):

        torch.manual_seed(seed)
        # print(f"For model {model_name} and dataset {lang}\n")

        self.best_result = [-1., -1., -1., -1.]
        self.best_epoch = -1
        self.tr_pred_best = None
        self.te_pred_best = None

        # Loop for number of training iterations per fold
        for i in range(1, iters+1):

            # Set start time
            start_time = time.time()

            train_loss = self.train_step(train_loader)

            # Eval
            test_loss, te_pred, result = self.test_step(test_loader)

            # Check if current f1 score is best so far for individual model, print both current and best results
            self.update_best(train_loader, te_pred, i, result)

            # Compute time
            elapsed = time.time() - start_time
            
            # Print Results
            print('epoch {}: train loss {:.4f} test loss {:.4f} time: {:.1f}s'.format(i, train_loss, test_loss, elapsed))
            print('predict: test acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(*result))
            print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result))

        print(f'Best Epoch {self.best_epoch}')

        return self.best_result, self.tr_pred_best, self.te_pred_best

class MultiTaskTrainer():
    
    def __init__(self, model, criterion, optimizer, device):
        
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        
    def infer_step(self, loader):
        """Given a model and dataloader, perform inference on all data in the dataloader"""
        with torch.no_grad():
            self.model.eval()
            output_first = []
            output_second = []
            for batch in loader:
                batch = [e.to(self.device) for e in batch]
                x, _, _, sen_lens, doc_lens  = batch
                h_first, h_second = self.model(x, sen_lens, doc_lens)
                pred_first, pred_second = self.model.predict(h_first, h_second)
                output_first.extend(list(pred_first.cpu().numpy()))
                output_second.extend(list(pred_second.cpu().numpy()))
        output_first = np.array(output_first)
        output_second = np.array(output_second)
        return output_first, output_second
        
    def train_step(self, loader):
        
        # Training loop over minibatch
        losses = []
        total_samples = 0
        
        for j, batch in enumerate(loader):
            self.model.train()
            batch = [x.to(self.device) for x in batch]
            
            x, y_first, y_second, sen_lens, doc_lens  = batch
            h_first, h_second = self.model(x, sen_lens, doc_lens)
            loss = self.criterion(h_first, h_second, sen_lens, doc_lens, y_first, y_second)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            n = len(batch[0])
            
            losses.append(float(loss) * n)
            total_samples += n
            
        # loss = sum(losses) / total_samples
        loss = sum(losses)

        return loss
    
    def test_step(self, loader):

        y_first_true = []
        y_second_true = []
        y_first_pred = []
        y_second_pred = []
        
        losses = [] # done
        all_doc_lens = []
        total_samples = 0

        with torch.no_grad():
            self.model.eval()

            for i, batch in enumerate(loader):

                batch = [x.to(self.device) for x in batch]

                x, y_first, y_second, sen_lens, doc_lens = batch

                # Forward pass on test data
                h_first, h_second = self.model(x, sen_lens, doc_lens)

                # Calculate test loss
                loss = self.criterion(h_first, h_second, sen_lens, doc_lens, y_first, y_second)

                # Predict on test data
                first_pred, second_pred = self.model.predict(h_first, h_second)

                y_first_true.append(y_first)
                y_second_true.append(y_second)
                
                y_first_pred.append(first_pred)
                y_second_pred.append(second_pred)
                
                all_doc_lens.append(doc_lens)

                n = len(batch[0])
                losses.append(float(loss) * n)
                total_samples += n

        # loss = sum(losses) / total_samples
        loss = sum(losses)
        
        y_first_true = torch.concat(y_first_true)
        y_second_true = torch.concat(y_second_true)
        y_first_pred = torch.concat(y_first_pred)
        y_second_pred = torch.concat(y_second_pred)
        doc_lens = torch.concat(all_doc_lens)

        # Compute test metrics
        first_targets = torch.argmax(y_first_true, dim=-1)
        second_targets = torch.argmax(y_second_true, dim=-1)
        result_first = compute_metrics(first_targets, y_first_pred, doc_len=doc_lens, mask=True)
        result_second = compute_metrics(second_targets, y_second_pred, doc_len=doc_lens, mask=True)

        return loss, y_first_pred, y_second_pred, result_first, result_second
    
    def update_best(self, train_loader, te_pred_first, te_pred_second, curr_epoch, result_first, result_second):

        f1_avg = (result_first[-1] + result_second[-1]) / 2.
        
        if f1_avg > self.best_f1_avg:
            self.best_f1_avg = f1_avg
            self.best_result_avg_first = result_first
            self.best_result_avg_second = result_second
            self.best_epoch = curr_epoch

            # Get predictions of best model
            self.te_pred_first_best = te_pred_first.cpu().numpy()
            self.te_pred_second_best = te_pred_second.cpu().numpy()
            self.tr_pred_first_best, self.tr_pred_second_best = self.infer_step(train_loader)

    def fit(self, train_loader, test_loader, iters=20, seed=123, first_label='emotion', second_label='cause'):

        self.best_result_first = [-1., -1., -1., -1.]
        self.best_result_second = [-1., -1., -1., -1.]
        
        self.best_result_avg_first = [-1., -1., -1., -1.]
        self.best_result_avg_second = [-1., -1., -1., -1.]
        
        self.best_f1_avg = -1
        self.best_epoch = -1
        self.tr_pred_first_best, self.tr_pred_second_best = None, None
        self.te_pred_first_best, self.te_pred_second_best = None, None
        
        torch.manual_seed(seed)

        max_f1_second, max_f1_first, max_f1_avg = [-1.] * 3

        # Loop for number of training iterations per fold
        for i in range(1, iters+1):

            # Set start time
            start_time = time.time()

            train_loss = self.train_step(train_loader)

            # EVALUATION
            test_loss, te_first_pred, te_second_pred, result_first, result_second = self.test_step(test_loader)

            # Update best result for first model
            self.best_result_first = result_first if result_first[-1] > self.best_result_first[-1] else self.best_result_first
            print(f'{first_label}_predict: ' + 'test acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(*result_first))
            print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result_first))

            # Update best result for second model
            self.best_result_second = result_second if result_second[-1] > self.best_result_second[-1] else self.best_result_second
            print(f'{second_label}_predict ' + 'test acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(*result_second))
            print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result_second))

            """For both Models"""
            
            # Check if current f1 score is best so far for individual model, print both current and best results
            self.update_best(train_loader, te_first_pred, te_second_pred, i, result_first, result_second)

            # Print Average max metrics
            print(f'Average max {first_label}: ' + 'max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}'.format(*self.best_result_avg_first))
            print(f'Average max {second_label}: ' + 'max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result_avg_second))

            elapsed = time.time() - start_time
            print('epoch {}: train loss {:.4f} test loss {:.4f} time: {:.1f}s'.format(i, train_loss, test_loss, elapsed))
            
        print(f'Best Epoch {self.best_epoch}')
        
        return self.best_result_avg_first, self.best_result_avg_second, self.tr_pred_first_best, self.tr_pred_second_best, self.te_pred_first_best, self.te_pred_second_best

class PairTrainer():
    
    def __init__(self, model, criterion, optimizer, device):
        
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        
    def train_step(self, loader):
        
        # Training loop over minibatch
        losses = []
        total_samples = 0
        
        for j, batch in enumerate(loader):
            self.model.train()
            batch = [x.to(self.device) for x in batch]
            
            # x, y, sen_lens, distance = batch
            features = batch[:-1]
            y = batch[-1]
            
            # out = self.model(x, sen_lens, distance)
            out = self.model(*features)
            
            loss = self.criterion(out, y)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            n = len(batch[0])
            
            losses.append(float(loss) * n)
            total_samples += n
            
        # loss = sum(losses) / total_samples
        loss = sum(losses)

        return loss

    def infer_step(self, loader):
        """Given a model and dataloader, perform inference on all data in the dataloader"""
        with torch.no_grad():
            self.model.eval()
            output = []
            for batch in loader:
                batch = [e.to(self.device) for e in batch]
                
                # x, y, sen_lens, distance = batch
                features = batch[:-1]
                y = batch[-1]

                # out = self.model(x, sen_lens, distance)
                out = self.model(*features)
                
                pred = self.model.predict(out)
                output.extend(list(pred.cpu().numpy()))
        output = np.array(output)
        return output
    
    def test_step(self, loader, n_true):

        y_true = []
        y_pred = []
        losses = [] # done
        all_doc_lens = []
        total_samples = 0

        with torch.no_grad():
            self.model.eval()

            for i, batch in enumerate(loader):

                batch = [x.to(self.device) for x in batch]

                # x, y, sen_lens, distance = batch
                features = batch[:-1]
                y = batch[-1]

                # out = self.model(x, sen_lens, distance)
                out = self.model(*features)

                # Calculate test loss
                loss = self.criterion(out, y)

                # Predict on test data
                pred = self.model.predict(out)

                y_true.append(y)
                y_pred.append(pred)

                n = len(batch[0])
                losses.append(float(loss) * n)
                total_samples += n

        # loss = sum(losses) / total_samples
        loss = sum(losses)
        
        y_true = torch.concat(y_true)
        y_pred = torch.concat(y_pred)

        # Compute test metrics
        targets = torch.argmax(y_true, dim=-1)
        acc, p, r, f1 = compute_metrics(targets, y_pred)
        result = [acc, p, r, f1]
        
        # additional metrics
        adj_p, adj_r, adj_f1, o_p, o_r, o_f1, keep_rate = pair_evaluation(targets, y_pred, n_true)
        
        adjusted_result = [adj_p, adj_r, adj_f1]
        original_result = [o_p, o_r, o_f1]
        
        return loss, y_pred, result, adjusted_result, original_result, keep_rate

    def fit(self, train_loader, test_loader, n, iters=10, seed=123):
        
        max_acc_subtask, max_keep_rate, max_p, max_r, max_f1 = -1., -1., -1., -1., -1.

        for i in range(1, iters+1):

            # Set start time
            start_time = time.time()
            
            # Train
            train_loss = self.train_step(train_loader)

            # Eval
            test_loss, y_test_pred, result, adjusted_result, original_result, keep_rate = self.test_step(test_loader, n)
            
            # Get test accuracy
            max_acc_subtask = result[0] if result[0] > max_acc_subtask else max_acc_subtask
            
            p, r, f1 = adjusted_result
            
            if f1 > max_f1:
                max_keep_rate, max_p, max_r, max_f1 = keep_rate, p, r, f1
                
            elapsed = time.time() - start_time
            print('epoch {}: train loss {:.4f} test loss {:.4f} time: {:.1f}s'.format(i, train_loss, test_loss, elapsed))
            
            print('max_acc_subtask: {:.4f} \n'.format(max_acc_subtask))
            print('pair filter keep rate: {}'.format(keep_rate))
            print('first o_p {:.4f} o_r {:.4f} o_f1 {:.4f}'.format(*original_result))
            print('second p {:.4f} r {:.4f} f1 {:.4f}'.format(*result[1:]))
            print('both p {:.4f} r {:.4f} f1 {:.4f}'.format(*adjusted_result))
            print('max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(max_p, max_r, max_f1))
            
        return max_acc_subtask, max_keep_rate, max_p, max_r, max_f1, original_result

class End2EndTrainer():
    
    def __init__(self, model, criterion, optimizer, device):
        
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        
        # Initialize metrics
        self.best_f1 = -1.
        self.best_epoch = -1
        
        # Best result for individual tasks
        self.best_result_first = [-1., -1., -1., -1.]
        self.best_result_second = [-1., -1., -1., -1.]
        self.best_result_pair = [-1., -1., -1., -1.]
        
        # Best result for overall task (pair classification)
        self.best_result_avg_first = [-1., -1., -1., -1.]
        self.best_result_avg_second = [-1., -1., -1., -1.]
        self.best_result_avg_pair = [-1., -1., -1., -1.]
        
    def infer_step(self, loader):
        
        """Given a model and dataloader, perform inference on all data in the dataloader"""
        with torch.no_grad():
            self.model.eval()
            output_first = []
            output_second = []
            output_pair = []
            for batch in loader:
                batch = [e.to(self.device) for e in batch]
                
                x, _, _, sen_lens, doc_lens, _, distance, _ = batch
                h_first, h_second, h_pair = self.model(x, distance)
                ###h_first, h_second, h_pair = self.model(x, sen_lens, doc_lens, distance)
                pred_first, pred_second, pred_pair = self.model.predict(h_first, h_second, h_pair)
                
                output_first.extend(list(pred_first.cpu().numpy()))
                output_second.extend(list(pred_second.cpu().numpy()))
                output_pair.extend(list(pred_pair.cpu().numpy()))
        output_first = np.array(output_first)
        output_second = np.array(output_second)
        output_pair = np.array(output_pair)
        return output_first, output_second, output_pair
        
    def train_step(self, loader):
        
        # Training loop over minibatch
        losses = []
        total_samples = 0
        
        for j, batch in enumerate(loader):
            
            print(f"iteration {j+1}")
            
            self.model.train()
            batch = [x.to(self.device) for x in batch]
            
            x, y_first, y_second, sen_lens, doc_lens, y_pair, distance, pair_id_all = batch
            h_first, h_second, h_pair = self.model(x, distance)
            ###h_first, h_second, h_pair = self.model(x, sen_lens, doc_lens, distance)
            loss = self.criterion(y_first, y_second, y_pair, h_first, h_second, h_pair, doc_lens) 
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            n = len(batch[0])
            
            losses.append(float(loss) * n)
            total_samples += n
            
        # loss = sum(losses) / total_samples
        loss = sum(losses)

        return loss
    
    def test_step(self, loader):

        y_first_true, y_second_true, y_pair_true = [], [], []
        y_first_pred, y_second_pred, y_pair_pred = [], [], []

        losses = [] # done
        all_doc_lens = []
        total_samples = 0

        with torch.no_grad():
            self.model.eval()

            for i, batch in enumerate(loader):

                batch = [x.to(self.device) for x in batch]
                
                x, y_first, y_second, sen_lens, doc_lens, y_pair, distance, pair_id_all = batch
                # Forward pass on test data
                h_first, h_second, h_pair = self.model(x, distance)
                ###h_first, h_second, h_pair = self.model(x, sen_lens, doc_lens, distance)
                # Calculate test loss
                loss = self.criterion(y_first, y_second, y_pair, h_first, h_second, h_pair, doc_lens)
                # Predict on test data
                first_pred, second_pred, pair_pred = self.model.predict(h_first, h_second, h_pair)

                y_first_true.append(y_first)
                y_second_true.append(y_second)
                y_pair_true.append(y_pair)
                
                y_first_pred.append(first_pred)
                y_second_pred.append(second_pred)
                y_pair_pred.append(pair_pred)
                
                all_doc_lens.append(doc_lens)

                n = len(batch[0])
                losses.append(float(loss) * n)
                total_samples += n

        # loss = sum(losses) / total_samples
        loss = sum(losses)
        
        y_first_true = torch.concat(y_first_true)
        y_second_true = torch.concat(y_second_true)
        y_pair_true = torch.concat(y_pair_true)
        
        y_first_pred = torch.concat(y_first_pred)
        y_second_pred = torch.concat(y_second_pred)
        y_pair_pred = torch.concat(y_pair_pred)
        
        doc_lens = torch.concat(all_doc_lens)

        # Compute label vector from one-hot
        first_targets = torch.argmax(y_first_true, dim=-1)
        second_targets = torch.argmax(y_second_true, dim=-1)
        pair_targets = torch.argmax(y_pair_true, dim=-1)
        
        # Compute metrics
        result_first = compute_metrics(first_targets, y_first_pred, doc_len=doc_lens, mask=True)
        result_second = compute_metrics(second_targets, y_second_pred, doc_len=doc_lens, mask=True)
        
        # Since pair_metrics expects a one_hot vector, we convert back to it
        result_pair = pair_metrics(F.one_hot(pair_targets, 2), F.one_hot(y_pair_pred, 2), doc_len=doc_lens)

        return loss, y_first_pred, y_second_pred, y_pair_pred, result_first, result_second, result_pair
    
    def update_best(self, curr_epoch, result_first, result_second, result_pair, save_path):
        
        # Update best for first classifier
        self.best_result_first = result_first if result_first[-1] > self.best_result_first[-1] else self.best_result_first

        # Update best for second classifier
        self.best_result_second = result_second if result_second[-1] > self.best_result_second[-1] else self.best_result_second

        # Update best for pair classifier
        self.best_result_pair = result_pair if result_pair[-1] > self.best_result_pair[-1] else self.best_result_pair

        # Store Best Overall Results (using pair f1 score as metric)
        curr_f1 = result_pair[-1]
        
        if curr_f1 > self.best_f1:

            # Save current best model
            torch.save(model.state_dict(), save_path)

            # Save best results
            self.best_epoch = curr_epoch
            self.best_f1 = curr_f1
            self.best_result_avg_first = result_first
            self.best_result_avg_second = result_second
            self.best_result_avg_pair = result_pair
            
    def fit(self, train_loader, test_loader, save_path, iters=10, seed=123, first_label='emotion', second_label='cause'):
        
        # Set seed
        torch.manual_seed(seed)

        # Loop for number of training iterations per fold
        for i in range(1, iters+1):
            
            # Set start time
            start_time = time.time()

            # Train Step
            train_loss = self.train_step(train_loader)
            
            # Test Step
            test_loss, te_first_pred, te_second_pred, te_pair_pred, result_first, result_second, result_pair = self.test_step(test_loader)
            
            # Update overall best metrics and save model if best one
            self.update_best(i, result_first, result_second, result_pair, save_path)
            
            # Print Compute time and losses
            elapsed = time.time() - start_time
            print('epoch {}: train loss {:.4f} test loss {:.4f} time: {:.1f}s'.format(i, train_loss, test_loss, elapsed))
            
            # Print metrics for first classifier
            print(f'{first_label}_predict: ' + 'val acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(*result_first))
            print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result_first))
            
            # Print metrics for second classifier
            print(f'{second_label}_predict: ' + 'val acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(*result_second))
            print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result_second))

            # Print metrics for pair classifier
            print('pair_predict: val acc {:.4f} p {:.4f} r {:.4f} f1 {:.4f}'.format(*result_pair))
            print('max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result_pair))
            
            # Print overall best metrics
            print(f'avg max {first_label}: ' + 'max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}'.format(*self.best_result_avg_first))
            print(f'avg max {second_label}: ' + 'max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}'.format(*self.best_result_avg_second))
            print('avg max pair: max_acc {:.4f} max_p {:.4f} max_r {:.4f} max_f1 {:.4f}\n'.format(*self.best_result_avg_pair))
            
        print(f'Best Epoch {self.best_epoch}')
        
        return self.best_result_avg_first, self.best_result_avg_second, self.best_result_avg_pair
