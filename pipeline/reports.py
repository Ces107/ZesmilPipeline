import os
import pandas as pd


def save_txt_report(txt_path, params, history, train_final, val_final, all_tests_metrics,
                    overfit_metrics, centers_info, partition_counts, fairness_metrics=None):
    """
    Generates a text report with the final information of the experimentation,
    including Train, Val and the three Test subsets (ALL, HCUV, HUSC).
    """
    with open(txt_path, 'w') as f:
        f.write("=== EXPERIMENT REPORT ===\n")
        f.write(f"Experiment Name: {params.get('experiment_name', 'NO_NAME')}\n\n")

        f.write("=== TRAINING PARAMETERS ===\n")
        for key, value in params.items():
            f.write(f"{key}: {value}\n")

        f.write("\n=== DATASET PARTITION ===\n")
        f.write(f"Train images: {partition_counts['train']}\n")
        f.write(f"Validation images: {partition_counts['val']}\n")
        f.write(f"Test images (ALL centers): {partition_counts['test']}\n")

        f.write("\n=== CENTERS USED ===\n")
        f.write(f"Train Centers: {', '.join(centers_info['train_centers'])}\n")
        f.write(f"Validation Centers: {', '.join(centers_info['val_centers'])}\n")

        f.write("\n=== TRAINING HISTORY PER EPOCH ===\n")
        for record in history:
            f.write(
                f"Epoch {record['epoch']}: "
                f"Train Loss: {record['train_loss']:.4f}, Acc: {record['train_acc']:.4f}, "
                f"Val Loss: {record['val_loss']:.4f}, Acc: {record['val_acc']:.4f}, "
                f"Val Weighted F1: {record['val_weighted_f1']:.4f}\n"
            )

        f.write("\n=== FINAL METRICS ===\n")

        # Train and Val
        f.write(">> Train:\n")
        f.write(f"Loss: {train_final['loss']:.4f}, Acc: {train_final['acc']:.4f}, Balanced Acc: {train_final['balanced_acc']:.4f}, Weighted F1: {train_final['weighted_f1']:.4f}\n")
        f.write(">> Val:\n")
        f.write(f"Loss: {val_final['loss']:.4f}, Acc: {val_final['acc']:.4f}, Balanced Acc: {val_final['balanced_acc']:.4f}, Weighted F1: {val_final['weighted_f1']:.4f}\n")

        # Tests (ALL, HCUV, HUSC)
        for subset_name, metrics in all_tests_metrics.items():
            f.write(f">> Test ({subset_name}):\n")
            f.write(f"Loss: {metrics['loss']:.4f}, Acc: {metrics['acc']:.4f}, Balanced Acc: {metrics['balanced_acc']:.4f}, Weighted F1: {metrics['weighted_f1']:.4f}\n")
            roc_auc_txt = metrics['roc_auc'] if metrics['roc_auc'] is not None else 'N/A'
            f.write(f"ROC AUC: {roc_auc_txt}\n")
            f.write("\n=== CLASSIFICATION REPORT ===\n")
            f.write(pd.DataFrame(metrics['classification_report']).to_string())
            f.write("\n=== CONFUSION MATRIX ===\n")
            f.write(pd.DataFrame(metrics['confusion_matrix']).to_string())
            f.write("\n--------------------------------\n")

        f.write("\n=== OVERFITTING (Val - Train) ===\n")
        f.write(f"ΔLoss: {overfit_metrics['loss']:+.4f}, ΔAcc: {overfit_metrics['acc']:+.4f}, "
                f"ΔWeighted F1: {overfit_metrics['weighted_f1']:+.4f}\n")

        if fairness_metrics is not None:
            f.write("\n=== CENTER FAIRNESS ===\n")
            gap = fairness_metrics.get('weighted_f1_gap', 0.0)
            f.write(f"Weighted F1 Gap (HCUV - HUSC): {gap:+.4f}\n")

    print(f"TXT report saved in '{txt_path}'")


def save_excel_report(xls_path, params, history, train_final, val_final, all_tests_metrics,
                      overfit_metrics, centers_info, partition_counts, partition_center_counts, fairness_metrics=None):
    """
    Generates an Excel report with multiple sheets, including:
    - Parameters
    - Data Partition (merged with Partition by Center)
    - Training History
    - Final Metrics (Train, Val, and each Test subset)
    - Overfitting metrics
    - Per-class metrics and classification report for Test_ALL
    - Confusion matrices for all Test subsets
    - ROC curve data for Test_ALL
    """
    with pd.ExcelWriter(xls_path) as writer:
        # 1) Parameters Sheet
        params_df = pd.DataFrame(list(params.items()), columns=['Parameter', 'Value'])
        params_df.to_excel(writer, sheet_name='Parameters', index=False)

        # 2) Partition Info + Partition by Center in the same sheet
        partition_df = pd.DataFrame({
            'Dataset': ['Train', 'Validation', 'Test (ALL)'],
            'Images': [partition_counts['train'], partition_counts['val'], partition_counts['test']]
        })
        partition_df.to_excel(writer, sheet_name='Partition_Info', index=False, startrow=0, startcol=0)

        # Leave a blank row, then write the partition by center below
        start_row = len(partition_df) + 2
        center_data = {
            "TRAIN": [
                partition_center_counts["TRAIN"].get("HUSC", 0),
                partition_center_counts["TRAIN"].get("HCUV", 0)
            ],
            "VAL": [
                partition_center_counts["VAL"].get("HUSC", 0),
                partition_center_counts["VAL"].get("HCUV", 0)
            ],
            "TEST": [
                partition_center_counts["TEST"].get("HUSC", 0),
                partition_center_counts["TEST"].get("HCUV", 0)
            ]
        }
        partition_center_df = pd.DataFrame(center_data, index=["HUSC", "HCUV"])
        partition_center_df.to_excel(writer, sheet_name="Partition_Info", startrow=start_row, startcol=0)

        # 3) Training History
        history_df = pd.DataFrame(history)
        history_df.to_excel(writer, sheet_name='Training_History', index=False)

        # 4) Final Metrics (Train, Val and each Test subset)
        final_rows = [
            {
                'Dataset': 'Train',
                'Loss': train_final['loss'],
                'Accuracy': train_final['acc'],
                'Balanced Accuracy': train_final['balanced_acc'],
                'Macro F1': train_final['macro_f1'],
                'Micro F1': train_final['micro_f1'],
                'Weighted F1': train_final['weighted_f1'],
                'ROC AUC': None
            },
            {
                'Dataset': 'Val',
                'Loss': val_final['loss'],
                'Accuracy': val_final['acc'],
                'Balanced Accuracy': val_final['balanced_acc'],
                'Macro F1': val_final['macro_f1'],
                'Micro F1': val_final['micro_f1'],
                'Weighted F1': val_final['weighted_f1'],
                'ROC AUC': None
            }
        ]
        for subset_name, metrics in all_tests_metrics.items():
            final_rows.append({
                'Dataset': f"Test_{subset_name}",
                'Loss': metrics['loss'],
                'Accuracy': metrics['acc'],
                'Balanced Accuracy': metrics['balanced_acc'],
                'Macro F1': metrics['macro_f1'],
                'Micro F1': metrics['micro_f1'],
                'Weighted F1': metrics['weighted_f1'],
                'ROC AUC': metrics['roc_auc']
            })
        final_df = pd.DataFrame(final_rows)
        final_df.to_excel(writer, sheet_name='Final_Metrics', index=False)

        # 5) Overfitting
        overfit_df = pd.DataFrame({
            'Metric': ['Loss', 'Accuracy', 'Weighted F1'],
            'Delta':  [overfit_metrics['loss'], overfit_metrics['acc'], overfit_metrics['weighted_f1']]
        })
        overfit_df.to_excel(writer, sheet_name='Overfitting', index=False)

        # Retrieve advanced metrics for Test_ALL to fill class-based sheets
        adv_metrics_all = all_tests_metrics['ALL']

        # 6) Per-Class Metrics for Test_ALL
        per_class_df = pd.DataFrame({
            'Class':     list(range(6)),
            'Precision': adv_metrics_all['precision_per_class'],
            'Recall':    adv_metrics_all['recall_per_class'],
            'F1 Score':  adv_metrics_all['f1_per_class']
        })
        per_class_df.to_excel(writer, sheet_name='Per_Class_ALL', index=False)

        # 7) Classification Report for Test_ALL
        cls_report_df = pd.DataFrame(adv_metrics_all['classification_report']).transpose()
        cls_report_df.to_excel(writer, sheet_name='Classification_Report_ALL', index=True)

        # 8) Training Chart Data
        chart_df = pd.DataFrame(history)[['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc']]
        chart_df.rename(columns={
            'epoch':       'Epoch',
            'train_loss':  'Train Loss',
            'train_acc':   'Train Accuracy',
            'val_loss':    'Val Loss',
            'val_acc':     'Val Accuracy'
        }, inplace=True)
        chart_df.to_excel(writer, sheet_name="Training_Chart", index=False)

        # 9) ROC Curve Data for Test_ALL
        import numpy as np
        from sklearn.metrics import roc_curve
        from sklearn.preprocessing import label_binarize

        y_true_all = np.array(adv_metrics_all['labels'])
        y_probs_all = np.array(adv_metrics_all['probs'])
        y_true_bin = label_binarize(y_true_all, classes=list(range(6)))
        fpr, tpr, thresholds = roc_curve(y_true_bin.ravel(), y_probs_all.ravel())
        roc_df = pd.DataFrame({
            'Threshold': thresholds,
            'FPR':       fpr,
            'TPR':       tpr
        })
        roc_df.to_excel(writer, sheet_name="ROC_Curve_ALL", index=False)

        # 10) Confusion Matrices for all Test subsets
        for subset_name, metrics in all_tests_metrics.items():
            cm_df = pd.DataFrame(
                metrics['confusion_matrix'],
                index=[f'True {i}' for i in range(6)],
                columns=[f'Pred {i}' for i in range(6)]
            )
            cm_df.to_excel(writer, sheet_name=f"Confusion_Matrix_{subset_name}", index=True)

        if fairness_metrics is not None:
            gap = fairness_metrics.get('weighted_f1_gap', 0.0)
            fairness_df = pd.DataFrame({
                'Center': ['HCUV', 'HUSC'],
                'Weighted F1': [all_tests_metrics['HCUV']['weighted_f1'], all_tests_metrics['HUSC']['weighted_f1']]
            })
            fairness_df.to_excel(writer, sheet_name='Center_Fairness', index=False)
            pd.DataFrame({'Weighted F1 Gap (HCUV-HUSC)': [gap]}).to_excel(
                writer, sheet_name='Center_Fairness', startrow=len(fairness_df) + 2, index=False)

    print(f"Excel report saved in '{xls_path}'")


def save_plots(output_dir, experiment_name, history, all_tests_metrics):
    """Generate and save training curves, center performance and confusion matrices."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)
    hist_df = pd.DataFrame(history)
    if not hist_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(hist_df['epoch'], hist_df['train_loss'], label='Train')
        axes[0].plot(hist_df['epoch'], hist_df['val_loss'], label='Val')
        axes[0].set_title('Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].legend()
        axes[1].plot(hist_df['epoch'], hist_df['train_acc'], label='Train')
        axes[1].plot(hist_df['epoch'], hist_df['val_acc'], label='Val')
        axes[1].set_title('Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{experiment_name}_training.png"))
        plt.close(fig)

    centers = ['HCUV', 'HUSC']
    f1_scores = [all_tests_metrics[c]['weighted_f1'] for c in centers]
    fig, ax = plt.subplots(figsize=(4, 4))
    sns.barplot(x=centers, y=f1_scores, ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Weighted F1')
    ax.set_title('Center Comparison')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{experiment_name}_center_f1.png"))
    plt.close(fig)

    for subset_name, metrics in all_tests_metrics.items():
        cm = metrics['confusion_matrix']
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(f'Confusion Matrix {subset_name}')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{experiment_name}_confusion_{subset_name}.png"))
        plt.close(fig)
