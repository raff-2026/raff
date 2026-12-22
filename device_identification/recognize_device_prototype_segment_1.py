import copy
import os
import pickle
import random
import collections
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score


MAX_LEN = 200
# MAX_LEN = 300
MIN_LEN = 50
my_sample_path = r'/Users/jfli/PycharmProjects/happy_cross_device/samples_segment/'

# ----- ResNet-style 1D CNN Residual Block -----
class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, downsample=False, dropout=0.2):
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.skip = nn.Sequential()
        if downsample or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu(out)
        return out

# ----- FlowEncoder with Variational Inference -----
class FlowEncoder(nn.Module):
    def __init__(self, input_dim=1, dropout_p=0.3, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            ResidualBlock1D(input_dim, 64),
            ResidualBlock1D(64, 128, downsample=True),
            ResidualBlock1D(128, 128),
            nn.AdaptiveAvgPool1d(1)
        )
        self.mlp = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(256, latent_dim)
        )
        self.output_dim = latent_dim

    def forward(self, x):
        x = x.unsqueeze(1).float()               # [B, 1, T]
        x = self.encoder(x).squeeze(-1)          # [B, 128]
        z = self.mlp(x)                          # [B, latent_dim]
        return z

# ----- Multi-Prototype Domain Classifier -----
class MultiPrototypeDomainClassifier(nn.Module):
    def __init__(self, encoder, rep_dim=128, num_domains=3, k_prototypes=3):
        super().__init__()
        self.encoder = encoder
        self.num_domains = num_domains
        self.k = k_prototypes
        self.rep_dim = rep_dim
        self.prototypes = nn.Parameter(torch.randn(num_domains * k_prototypes, rep_dim))

    def forward(self, x):
        z = self.encoder(x)  # [B, dim]
        z = F.normalize(z, dim=1)  # [B, dim]
        protos = F.normalize(self.prototypes, dim=1)  # [D*K, dim]

        # 相似度计算并 reshape: [B, D*K] → [B, D, K]
        sim = torch.matmul(z, protos.T)  # [B, D*K]
        sim = sim.view(z.size(0), self.num_domains, self.k)  # [B, D, K]

        # 不加 softmax：直接取每个 domain 的最大相似度作为该域的打分
        sim_agg, _ = torch.max(sim, dim=2)  # [B, D]

        return z, sim_agg

    def forward_1(self, x):
        z = self.encoder(x)  # [B, dim]
        z = F.normalize(z, dim=1)  # [B, dim]
        protos = F.normalize(self.prototypes, dim=1)  # [D*K, dim]

        # 相似度计算并 reshape: [B, D*K] → [B, D, K]
        sim = torch.matmul(z, protos.T)  # [B, D*K]
        sim = sim.view(z.size(0), self.num_domains, self.k)  # [B, D, K]

        # softmax 聚合 K 个 prototype
        weights = F.softmax(sim, dim=2)  # [B, D, K]
        sim_agg = torch.sum(sim * weights, dim=2)  # [B, D]：每个域的加权相似度

        return z, sim_agg

    def forward_2(self, x):
        z = self.encoder(x)  # [B, dim]
        z = F.normalize(z, dim=1)  # [B, dim]
        protos = F.normalize(self.prototypes, dim=1)  # [D*K, dim]

        # 相似度计算并 reshape: [B, D*K] → [B, D, K]
        sim = torch.matmul(z, protos.T)  # [B, D*K]
        sim = sim.view(z.size(0), self.num_domains, self.k)  # [B, D, K]

        # softmax 聚合 K 个 prototype
        sim_agg = torch.sum(sim, dim=2)  # [B, D]：每个域的加权相似度

        return z, sim_agg

# ----- Prototype Separation Loss -----
def prototype_separation_loss(prototypes, margin=0.5):
    normed = F.normalize(prototypes, dim=1)              # [D*K, dim]
    sim = torch.matmul(normed, normed.T)                # cosine similarity matrix [D*K, D*K]
    mask = 1 - torch.eye(sim.size(0), device=sim.device)
    separation = F.relu(sim - margin) * mask             # penalize if sim > margin
    return separation.mean()

# ----- Synthetic Flow Generator -----
def generate_synthetic_flows(num_samples=1000, max_len=100, num_classes=10, num_domains=3):
    flows = []
    y_class = []
    y_domain = []
    for _ in range(num_samples):
        length = np.random.randint(20, max_len+1)
        flow = np.random.randint(-1514, 1515, length)
        flow = np.pad(flow, (0, max_len - length), constant_values=0)
        flows.append(flow)
        y_class.append(np.random.randint(0, num_classes))
        y_domain.append(np.random.randint(0, num_domains))
    return torch.tensor(flows, dtype=torch.float32), torch.tensor(y_class), torch.tensor(y_domain)

# ----- NT-Xent Contrastive Loss -----
def contrastive_loss(z, labels, temperature=0.5):
    z = F.normalize(z, dim=1)
    sim_matrix = torch.mm(z, z.T) / temperature
    batch_size = z.size(0)
    device = labels.device
    loss = 0.0
    for i in range(batch_size):
        anchor_label = labels[i]
        anchor_sim = sim_matrix[i]
        idx = torch.arange(batch_size, device=device)
        pos_mask = (labels == anchor_label) & (idx != i)
        neg_mask = labels != anchor_label

        pos_sim = anchor_sim[pos_mask]
        neg_sim = anchor_sim[neg_mask]

        if pos_sim.numel() == 0:
            continue

        pos_exp = torch.exp(pos_sim).sum()
        neg_exp = torch.exp(neg_sim).sum() + 1e-8

        loss_i = -torch.log(pos_exp / (pos_exp + neg_exp))
        loss += loss_i

    return loss / batch_size


def load_task_profile():
    task_profile = np.array(pd.read_csv(r'task_profile_segment.txt')).tolist()
    task_profile_table = collections.defaultdict(dict)
    device_set = set()
    for i in range(len(task_profile)):
        app_name = task_profile[i][0]
        action_index = task_profile[i][1]
        device_name = task_profile[i][2]
        if device_name not in my_active_device_list:
            continue
        device_set.add(device_name)
        action_key = (app_name,action_index)
        task_profile_table[action_key][device_name] = app_name+'_'+str(action_index)+'_'+device_name
    device_list = list(device_set)
    device_list = sorted(device_list)
    task_list = list(task_profile_table.keys())
    task_list = sorted(task_list)
    return task_profile_table, task_list, device_list


def list_all_task(folder_path):
    all_file_table = collections.defaultdict(list)
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.__contains__('.pkl') is False:
                continue
            strs = file.replace('.pkl', '').split('_')
            if len(strs) < 3:
                continue
            app_name = strs[0]
            action_index = int(strs[1])
            device_name = strs[2]
            task_name = app_name+'_'+str(action_index)+'_'+device_name
            full_path = os.path.join(root, file)
            all_file_table[task_name].append(full_path)
    return all_file_table


def load_data():
    task_profile_table, task_list, device_list = load_task_profile()
    all_file_table = list_all_task(my_sample_path)
    flows = []
    task_labels = []
    device_labels = []
    task_label_table = {}
    device_label_table = {}
    device_index_list = []
    for task_name in task_list:
        if task_label_table.__contains__(task_name) is False:
            task_label_table[task_name] = len(task_label_table)
        for device_name in task_profile_table[task_name].keys():
            if device_label_table.__contains__(device_name) is False:
                device_label_table[device_name] = len(device_label_table)
                print(str(device_label_table[device_name]) + ':' + device_name)
                device_index_list.append(device_name)
            file_tag = task_profile_table[task_name][device_name]
            if all_file_table.__contains__(file_tag):
                sample_files = all_file_table[file_tag]
                for full_file_name in sample_files:
                    with open(full_file_name, 'rb') as file:
                        # samples, _  = pickle.load(file)
                        samples = pickle.load(file)
                    for sample in samples:
                        sample = sample[:MAX_LEN]
                        if len(sample) < MIN_LEN:
                            continue
                        packets = [x[1] for x in sample]
                        packets = np.array(packets)
                        packets = np.maximum(packets, -1514)
                        packets = np.minimum(packets, 1514)
                        packets = packets.tolist()
                        length = len(packets)
                        packets = np.pad(packets, (0, MAX_LEN - length), constant_values=0)
                        flows.append(packets)
                        task_labels.append(task_label_table[task_name])
                        device_labels.append(device_label_table[device_name])

    task_label_list = list(range(len(task_list)))
    random.shuffle(task_label_list)
    n = int(np.round(len(task_label_list)*my_task_train_ratio))
    n_1 = int(np.round(len(task_label_list) * my_task_validation_ratio))
    train_tasks = task_label_list[:n]
    validation_tasks = train_tasks[:n_1]
    train_tasks = train_tasks[n_1:]
    # test_tasks = task_label_list[n:]
    train_flows = []
    train_task_labels = []
    train_device_labels = []
    test_flows = []
    test_task_labels = []
    test_device_labels = []
    validation_flows = []
    validation_task_labels = []
    validation_device_labels = []
    for i in range(len(flows)):
        if task_labels[i] in train_tasks:
            train_flows.append(flows[i])
            train_task_labels.append(task_labels[i])
            train_device_labels.append(device_labels[i])
        elif task_labels[i] in validation_tasks:
            validation_flows.append(flows[i])
            validation_task_labels.append(task_labels[i])
            validation_device_labels.append(device_labels[i])
        else:
            test_flows.append(flows[i])
            test_task_labels.append(task_labels[i])
            test_device_labels.append(device_labels[i])
    return train_flows, train_task_labels, train_device_labels, test_flows, test_task_labels, test_device_labels, validation_flows, validation_task_labels, validation_device_labels, device_index_list


def load_data_1():
    task_profile_table, task_list, device_list = load_task_profile()
    all_file_table = list_all_task(my_sample_path)
    flows = []
    task_labels = []
    device_labels = []
    task_label_table = {}
    device_label_table = {}
    for task_name in task_list:
        if task_label_table.__contains__(task_name) is False:
            task_label_table[task_name] = len(task_label_table)
        for device_name in task_profile_table[task_name].keys():
            if device_label_table.__contains__(device_name) is False:
                device_label_table[device_name] = len(device_label_table)
                print(str(device_label_table[device_name]) + ':' + device_name)
            file_tag = task_profile_table[task_name][device_name]
            if all_file_table.__contains__(file_tag):
                sample_files = all_file_table[file_tag]
                for full_file_name in sample_files:
                    with open(full_file_name, 'rb') as file:
                        # samples, _  = pickle.load(file)
                        samples = pickle.load(file)
                    for sample in samples:
                        sample = sample[:MAX_LEN]
                        if len(sample) < MIN_LEN:
                            continue
                        packets = [x[1] for x in sample]
                        packets = np.array(packets)
                        packets = np.maximum(packets, -1514)
                        packets = np.minimum(packets, 1514)
                        packets = packets.tolist()
                        length = len(packets)
                        packets = np.pad(packets, (0, MAX_LEN - length), constant_values=0)
                        flows.append(packets)
                        task_labels.append(task_label_table[task_name])
                        device_labels.append(device_label_table[device_name])

    task_label_list = list(range(len(task_list)))
    random.shuffle(task_label_list)
    n = int(np.round(len(task_label_list)*my_task_train_ratio))
    train_tasks = task_label_list[:n]
    # test_tasks = task_label_list[n:]
    train_flows = []
    train_task_labels = []
    train_device_labels = []
    test_flows = []
    test_task_labels = []
    test_device_labels = []
    for i in range(len(flows)):
        if task_labels[i] in train_tasks:
            train_flows.append(flows[i])
            train_task_labels.append(task_labels[i])
            train_device_labels.append(device_labels[i])
        else:
            test_flows.append(flows[i])
            test_task_labels.append(task_labels[i])
            test_device_labels.append(device_labels[i])
    return train_flows, train_task_labels, train_device_labels, test_flows, test_task_labels, test_device_labels


def get_group_acc(predictions, groundtruth, show_info=True):
    result_table = collections.defaultdict(list)
    for i in range(len(groundtruth)):
        result_table[groundtruth[i]].append(predictions[i])
    acc_list = [[] for _ in range(len(group_sizes))]
    repeat_num = 100
    for device_label in result_table.keys():
        preds = result_table[device_label]
        for i in range(len(group_sizes)):
            for _ in range(repeat_num):
                sampled = random.sample(preds, group_sizes[i])
                most_common_element, count = collections.Counter(sampled).most_common(1)[0]
                if most_common_element == device_label:
                    acc_list[i].append(1)
                else:
                    acc_list[i].append(0)
    acc_list = np.array(acc_list)
    accs = np.mean(acc_list, axis=1).tolist()
    accs = [round(x, 4) for x in accs]
    if show_info:
        print(accs)
    return accs[-1]

def compute_F1(raw_predictions, raw_labels, active_label):
    predictions = np.zeros(len(raw_predictions))
    positive_index = np.argwhere(np.array(raw_predictions)==active_label).flatten().tolist()
    predictions[positive_index] = 1
    labels = np.zeros(len(raw_predictions))
    positive_index = np.argwhere(np.array(raw_labels) == active_label).flatten().tolist()
    labels[positive_index] = 1
    precision = precision_score(labels, predictions, zero_division=1)
    recall = recall_score(labels, predictions, zero_division=1)
    if precision == 0 and recall == 0:
        F1 = 0
    else:
        F1 = 2*(precision*recall)/(precision+recall)
    return F1


def get_F1(predictions, groundtruth, show_info=True):
    result_table = collections.defaultdict(list)
    for i in range(len(groundtruth)):
        result_table[groundtruth[i]].append(predictions[i])
    F1_list = [[] for _ in range(len(group_sizes))]
    cm_list = []
    repeat_num = 100
    device_labels = [x for x in result_table.keys()]
    device_labels = sorted(device_labels)
    for i in range(len(group_sizes)):
        labels = []
        ys = []
        for _ in range(repeat_num):
            for device_label in result_table.keys():
                preds = result_table[device_label]
                sampled = random.sample(preds, group_sizes[i])
                most_common_element, count = collections.Counter(sampled).most_common(1)[0]
                labels.append(device_label)
                ys.append(most_common_element)
        cm = confusion_matrix(labels, ys, normalize='true')
        cm_list.append(cm)
        for device_label in device_labels:
            F1 = compute_F1(ys, labels, device_label)
            F1_list[i].append(F1)

    if show_info:
        show_F1s = copy.deepcopy(F1_list)
        for i in range(len(show_F1s)):
            print(str(group_sizes[i])+':'+str([round(x, 3) for x in show_F1s[i]]))

    return F1_list, cm_list



# ----- Training Loop -----
def train():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    batch_size = 64
    lr = 1e-3
    num_epochs = 100

    train_flows, train_task_labels, train_device_labels, test_flows, test_task_labels, test_device_labels, validation_flows, validation_task_labels, validation_device_labels, device_index_list = load_data()

    rep_dim = len(set(train_device_labels)) * my_prototype_num
    # rep_dim = 128
    print('embedding dim:'+str(rep_dim))

    seen_classes = set(train_task_labels)
    unseen_classes = set(test_task_labels)
    validation_classes = set(validation_task_labels)

    flows = []
    flows.extend(train_flows)
    flows.extend(test_flows)
    flows.extend(validation_flows)
    y_class = []
    y_class.extend(train_task_labels)
    y_class.extend(test_task_labels)
    y_class.extend(validation_task_labels)
    y_domain = []
    y_domain.extend(train_device_labels)
    y_domain.extend(test_device_labels)
    y_domain.extend(validation_device_labels)

    num_classes = len(set(y_class))
    num_domains = len(set(y_domain))

    y_class = torch.tensor(y_class)
    y_domain = torch.tensor(y_domain)

    X = torch.from_numpy(np.array(flows)).float()
    # X = torch.tensor(flows, dtype=torch.float32)

    X = X / 1514.0  # Normalize to [-1, 1]

    train_idx = [i for i in range(len(y_class)) if y_class[i].item() in seen_classes]
    test_idx = [i for i in range(len(y_class)) if y_class[i].item() in unseen_classes]
    validation_idx = [i for i in range(len(y_class)) if y_class[i].item() in validation_classes]

    train_dataset = Subset(TensorDataset(X, y_domain), train_idx)
    test_dataset = Subset(TensorDataset(X, y_domain), test_idx)
    validation_dataset = Subset(TensorDataset(X, y_domain), validation_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    unseen_test_loader = DataLoader(test_dataset, batch_size=batch_size)
    validation_test_loader = DataLoader(validation_dataset, batch_size=batch_size)

    encoder = FlowEncoder(latent_dim=rep_dim)
    model = MultiPrototypeDomainClassifier(encoder, rep_dim, num_domains, k_prototypes=my_prototype_num).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    last_10_epochs = []

    for epoch in range(num_epochs):
        model.train()
        total_loss, total_acc = 0.0, 0.0
        total_sep_loss = 0.0
        for x, y_d in train_loader:
            x = x.to(device)
            y_d = y_d.to(device)

            z, logits = model(x)
            loss_cls = criterion(logits, y_d)
            loss_sep = prototype_separation_loss(model.prototypes, 0)
            loss = loss_cls + loss_sep

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_sep_loss += loss_sep.item() * x.size(0)
            total_acc += (logits.argmax(dim=1) == y_d).sum().item()

        avg_loss = total_loss / len(train_dataset)
        avg_sep_loss = total_sep_loss / len(train_dataset)
        avg_acc = total_acc / len(train_dataset)

        ##########validation#####################
        predictions = []
        groundtruth = []
        model.eval()
        with torch.no_grad():
            for x_u, y_d_u in validation_test_loader:
                x_u, y_d_u = x_u.to(device), y_d_u.to(device)
                _, logits_u = model(x_u)
                pred_u = logits_u.argmax(dim=1)
                predictions.extend(pred_u.cpu().numpy().tolist())
                groundtruth.extend(y_d_u.cpu().numpy().tolist())
        validation_acc = np.mean(np.array(predictions) == np.array(groundtruth))
        print('validation acc:'+str(validation_acc))
        ##########################################

        predictions = []
        groundtruth = []
        # Evaluate on unseen class
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x_u, y_d_u in unseen_test_loader:
                x_u, y_d_u = x_u.to(device), y_d_u.to(device)
                _, logits_u = model(x_u)
                pred_u = logits_u.argmax(dim=1)
                correct += (pred_u == y_d_u).sum().item()
                total += y_d_u.size(0)
                predictions.extend(pred_u.cpu().numpy().tolist())
                groundtruth.extend(y_d_u.cpu().numpy().tolist())
        unseen_acc = correct / total

        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}, sep_Loss = {avg_sep_loss:.4f}, Domain Acc = {avg_acc:.4f}, >> Unseen Class Domain Acc = {unseen_acc:.4f}")
        # get_group_acc(predictions, groundtruth)
        F1_list, cm_list = get_F1(predictions, groundtruth)

        cm = confusion_matrix(groundtruth, predictions, normalize='true')
        print("Confusion Matrix:")
        print(cm)

        if epoch >= num_epochs - 10:
            last_10_epochs.append({
                'epoch': epoch + 1, 'validation acc': float(validation_acc),
                'F1': F1_list, 'confusion matrix': cm_list})

        # Fixed epochs; do not choose a stopping epoch using test F1.
        # if validation_acc >= validation_acc_threshold and epoch >= min_epoch_num:
        #     break

    selected = max(last_10_epochs, key=lambda r: (r['validation acc'], r['epoch']))
    F1_list = selected['F1']
    cm_list = selected['confusion matrix']

    result_table = {}
    result_table['device list'] = device_index_list
    result_table['segment number list'] = group_sizes
    result_table['F1'] = F1_list
    result_table['confusion matrix'] = cm_list
    with open(output_file_name, 'wb') as file:
        pickle.dump(result_table, file)
        print('output ' + output_file_name)


if __name__ == '__main__':
    output_file_name = r'device_recognition_result.pkl'
    validation_acc_threshold = 0.98
    min_epoch_num = 20
    my_prototype_num = 3
    my_active_device_list = []
    my_active_device_list.append('1A121FDF600B71')
    my_active_device_list.append('2dbb8d16')
    my_active_device_list.append('77b7048e')
    my_active_device_list.append('FA8361A00273')
    my_active_device_list.append('RFCW21JXNFF')
    group_sizes = [1, 5, 10, 20, 50, 100, 200, 500]
    my_task_train_ratio = 0.5
    my_task_validation_ratio = 0.1
    train()
    print('Done')
