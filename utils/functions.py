
import os
import fcntl
import torch
import numpy as np
import pandas as pd
import random
import logging
import copy
import torch.nn.functional as F

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, args, delta=1e-6):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.         
        """
        self.patience = args.wait_patience
        self.logger = logging.getLogger(args.logger_name)
        self.monitor = args.eval_monitor
        self.counter = 0
        self.best_score = 1e8 if self.monitor == 'loss' else 1e-6
        self.early_stop = False
        self.delta = delta
        self.best_model = None

    def __call__(self, score, model):
        
        better_flag = score <= (self.best_score - self.delta) if self.monitor == 'loss' else score >= (self.best_score + self.delta) 

        if better_flag:
            self.counter = 0
            self.best_model = copy.deepcopy(model)
            self.best_score = score 

        else:
            self.counter += 1
            self.logger.info(f'EarlyStopping counter: {self.counter} out of {self.patience}')  

            if self.counter >= self.patience:
                self.early_stop = True
         
def set_torch_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def set_output_path(args, save_model_name):

    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    pred_output_path = os.path.join(args.output_path, save_model_name)
    if not os.path.exists(pred_output_path):
        os.makedirs(pred_output_path)

    model_path = os.path.join(pred_output_path, args.model_path)
    if not os.path.exists(model_path):
        os.makedirs(model_path)

    return pred_output_path, model_path

def save_npy(npy_file, path, file_name):
    npy_path = os.path.join(path, file_name)
    np.save(npy_path, npy_file)

def load_npy(path, file_name):
    npy_path = os.path.join(path, file_name)
    npy_file = np.load(npy_path)
    return npy_file

def save_model(model, model_dir):

    save_model = model.module if hasattr(model, 'module') else model 
    model_file = os.path.join(model_dir, 'pytorch_model.bin')

    torch.save(save_model.state_dict(), model_file)

def restore_model(model, output_model_dir, device):
        import os, torch
        os.makedirs(output_model_dir, exist_ok=True)
        output_model_file = os.path.join(output_model_dir, 'pytorch_model.bin')
        # If we don't have a checkpoint yet, just return the model as-is
        if not os.path.exists(output_model_file):
            return model
        m = torch.load(output_model_file, map_location=device)
        state_dict = m.get('model_state_dict', m)
        model.load_state_dict(state_dict, strict=False)
        return model
    

def save_results(args, test_results, debug_args = None):
    
    if 'y_pred' in test_results.keys():
        pred_labels_path = os.path.join(args.model_output_path, 'y_pred.npy')

        del test_results['y_pred']

    if 'y_true' in test_results.keys():
        true_labels_path = os.path.join(args.model_output_path, 'y_true.npy')

        del test_results['y_true']

    # Ensure results directory exists
    if not os.path.exists(args.results_path):
        os.makedirs(args.results_path)

    var = [args.dataset, args.method, args.multimodal_method, args.text_backbone, args.log_id, args.seed]
    names = ['dataset', 'method', 'multimodal_method', 'text_backbone', 'log_id', 'seed']
    
    if debug_args is not None:
        var.extend([args[key] for key in debug_args.keys()])
        names.extend(debug_args.keys())
    
    vars_dict = {k:v for k,v in zip(names, var) }
    results = dict(test_results,**vars_dict)
    keys = list(results.keys())
    values = list(results.values())
    
    # Pick a dataset-specific default file name when the generic name is used
    user_results_file = getattr(args, 'results_file_name', None)
    if not user_results_file or user_results_file.lower() == 'results.csv':
        results_file_name = f"results_{args.dataset}.csv"
    else:
        results_file_name = user_results_file

    results_path_file = os.path.join(args.results_path, results_file_name)
    lock_file = results_path_file + '.lock'

    # Use a simple file lock to avoid concurrent write races
    with open(lock_file, 'w') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            if not os.path.exists(results_path_file) or os.path.getsize(results_path_file) == 0:
                ori = [values]
                df1 = pd.DataFrame(ori, columns=keys)
                df1.to_csv(results_path_file, index=False)
            else:
                df1 = pd.read_csv(results_path_file)
                new = pd.DataFrame(results, index=[1])
                df1 = pd.concat([df1, new], ignore_index=True)
                df1.to_csv(results_path_file, index=False)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)

    # Read back and print a compact confirmation
    data_diagram = pd.read_csv(results_path_file)
    abs_path = os.path.abspath(results_path_file)
    logger = logging.getLogger(args.logger_name)
    logger.info("Results saved to %s", abs_path)
    print('test_results', data_diagram)
