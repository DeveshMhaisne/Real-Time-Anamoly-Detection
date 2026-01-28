import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn import metrics
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from learner import Learner
from dataset import *
import argparse
import os

parser = argparse.ArgumentParser(description='PyTorch MIL Evaluation')
parser.add_argument('--modality', default='TWO', type=str, help='modality')
parser.add_argument('--input_dim', default=2048, type=int, help='input dimension')
parser.add_argument('--drop', default=0.6, type=float, help='dropout rate')
parser.add_argument('--checkpoint', default='./checkpoint/ckpt.pth', type=str, help='path to checkpoint')
args = parser.parse_args()

# Load test dataset
normal_test_dataset = Normal_Loader(is_train=0, modality=args.modality)
anomaly_test_dataset = Anomaly_Loader(is_train=0, modality=args.modality)

normal_test_loader = DataLoader(normal_test_dataset, batch_size=1, shuffle=False)
anomaly_test_loader = DataLoader(anomaly_test_dataset, batch_size=1, shuffle=False)

device = 'cpu'

# Load model
model = Learner(input_dim=args.input_dim, drop_p=args.drop).to(device)
checkpoint = torch.load(args.checkpoint, map_location=device)
model.load_state_dict(checkpoint['net'])
model.eval()

def evaluate():
    auc = 0
    all_gt = []
    all_scores = []
    
    with torch.no_grad():
        for i, (data, data2) in enumerate(zip(anomaly_test_loader, normal_test_loader)):
            inputs, gts, frames = data
            inputs = inputs.view(-1, inputs.size(-1)).to(device)
            score = model(inputs).cpu().numpy()
            score_list = np.zeros(frames[0])
            step = np.round(np.linspace(0, frames[0] // 16, 33))

            for j in range(32):
                score_list[int(step[j]) * 16:(int(step[j + 1])) * 16] = score[j]

            gt_list = np.zeros(frames[0])
            for k in range(len(gts) // 2):
                s = gts[k * 2]
                e = min(gts[k * 2 + 1], frames)
                gt_list[s - 1:e] = 1

            inputs2, gts2, frames2 = data2
            inputs2 = inputs2.view(-1, inputs2.size(-1)).to(device)
            score2 = model(inputs2).cpu().numpy()
            score_list2 = np.zeros(frames2[0])
            step2 = np.round(np.linspace(0, frames2[0] // 16, 33))

            for kk in range(32):
                score_list2[int(step2[kk]) * 16:(int(step2[kk + 1])) * 16] = score2[kk]

            gt_list2 = np.zeros(frames2[0])
            score_list3 = np.concatenate((score_list, score_list2), axis=0)
            gt_list3 = np.concatenate((gt_list, gt_list2), axis=0)

            all_gt.extend(gt_list3)
            all_scores.extend(score_list3)
            
            fpr, tpr, thresholds = metrics.roc_curve(gt_list3, score_list3, pos_label=1)
            auc += metrics.auc(fpr, tpr)

        final_auc = auc / 140
        print(f'Evaluation AUC: {final_auc:.4f}')
        
        threshold = 0.5  # Adjust based on ROC curve analysis
        predicted_labels = [1 if score > threshold else 0 for score in all_scores]
        
        # Classification Report
        print("Classification Report:")
        print(classification_report(all_gt, predicted_labels))
        
        # Confusion Matrix
        cm = confusion_matrix(all_gt, predicted_labels)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Anomaly'], yticklabels=['Normal', 'Anomaly'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.show()
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(all_gt, all_scores)
        plt.figure()
        plt.plot(recall, precision, marker='.', label='Model')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.show()
        
        # Sensitivity & Specificity
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        print(f'Sensitivity (Recall): {sensitivity:.4f}')
        print(f'Specificity: {specificity:.4f}')

if __name__ == '__main__':
    evaluate()
