import time
import torch
import numpy as np

from src.metrics import compute_metrics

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
        targets = torch.argmax(y_true, dim=2)
        acc, p, r, f1 = compute_metrics(y_pred.cpu(), targets.cpu(), doc_lens.cpu())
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
        
### Initialize fold-wide metrics lists
# acc_second_list, p_second_list, r_second_list, f1_second_list = [], [], [], []
# acc_pos_list, p_pos_list, r_pos_list, f1_pos_list = [], [], [], []

### Iterate over each cross validation fold
# for fold in range(1,n_folds+1):

from src.metrics import compute_metrics
import time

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
        first_targets = torch.argmax(y_first_true, dim=2)
        second_targets = torch.argmax(y_second_true, dim=2)
        result_first = compute_metrics(y_first_pred.cpu(), first_targets.cpu(), doc_lens.cpu())
        result_second = compute_metrics(y_second_pred.cpu(), second_targets.cpu(), doc_lens.cpu())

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
    