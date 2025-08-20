import torch
import torch.nn as nn
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, roc_auc_score,
    balanced_accuracy_score
)
from sklearn.preprocessing import label_binarize

def collate_fn(batch):
    # Batch size = 1 para MIL: (1, n_instances, 1024) y (1,)
    embeddings, label = batch[0]
    return embeddings.unsqueeze(0), label.unsqueeze(0)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct = 0.0, 0
    for embeddings, labels in loader:
        embeddings, labels = embeddings.to(device), labels.to(device)
        embeddings_squeezed = embeddings.squeeze(0)
        optimizer.zero_grad()
        logits, _ = model(embeddings_squeezed)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
    avg_loss = total_loss / len(loader)
    accuracy = correct / len(loader)
    print(f"[train_epoch] => Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
    return avg_loss, accuracy

def validate(model, loader, criterion, device, num_classes=6):
    model.eval()
    total_loss, correct = 0.0, 0
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for embeddings, labels in loader:
            embeddings, labels = embeddings.to(device), labels.to(device)
            embeddings_squeezed = embeddings.squeeze(0)
            logits, _ = model(embeddings_squeezed)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
    accuracy, avg_loss, cls_report, cm, f1_per_class, macro_f1, micro_f1, precision_per_class, recall_per_class, weighted_f1 = obtain_metrics(
        all_labels, all_preds, correct, loader, num_classes, total_loss)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    try:
        y_true_bin = label_binarize(all_labels, classes=list(range(num_classes)))
        roc_auc = roc_auc_score(y_true_bin, all_probs, multi_class='ovr', average='macro')
    except Exception as e:
        roc_auc = None
    metrics = {
        'loss': avg_loss,
        'acc': accuracy,
        'balanced_acc': balanced_acc,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'weighted_f1': weighted_f1,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'classification_report': cls_report,
        'confusion_matrix': cm,
        'roc_auc': roc_auc,
        'labels': all_labels,
        'preds': all_preds,
        'probs': all_probs
    }
    print(f"[validate] => Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}, Balanced Acc: {balanced_acc:.4f}, Macro F1: {macro_f1:.4f}, ROC AUC: {roc_auc if roc_auc is not None else 'N/A'}")
    return metrics


def obtain_metrics(all_labels, all_preds, correct, loader, num_classes, total_loss):
    avg_loss = total_loss / len(loader)
    accuracy = correct / len(loader)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    micro_f1 = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    precision_per_class = precision_score(all_labels, all_preds, average=None, labels=list(range(num_classes)),
                                          zero_division=0)
    recall_per_class = recall_score(all_labels, all_preds, average=None, labels=list(range(num_classes)),
                                    zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, labels=list(range(num_classes)), zero_division=0)
    cls_report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    return accuracy, avg_loss, cls_report, cm, f1_per_class, macro_f1, micro_f1, precision_per_class, recall_per_class, weighted_f1
