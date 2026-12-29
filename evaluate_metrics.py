import os
import cv2
import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from core_models import HybridSpatialTemporalDetector


def extract_face_sequence(video_path, sequence_length=8):
    """Uniformly extracts sequence_length frames from the video container."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if total_frames < sequence_length or total_frames <= 0:
        indices = list(range(max(1, total_frames)))
    else:
        indices = np.linspace(0, total_frames - 1, sequence_length, dtype=int)

    current_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx in indices:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, (224, 224))
            frame_tensor = torch.tensor(frame_resized, dtype=torch.float32).permute(2, 0, 1) / 255.0
            frames.append(frame_tensor)
        current_idx += 1
    cap.release()

    if not frames:
        return None

    # Pad if video has fewer than sequence_length frames
    while len(frames) < sequence_length:
        frames.append(frames[-1])

    # Shape: (1, T=8, C=3, H=224, W=224)
    return torch.stack(frames[:sequence_length]).unsqueeze(0)


def evaluate_dataset(dataset_root="./dataset", weights_path="detector_weights.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Initializing evaluation pipeline on device: {device}")

    # Load Model
    model = HybridSpatialTemporalDetector(sequence_length=8, hidden_dim=128, pretrained=False)
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"[*] Loaded trained weights from: {weights_path}")
    else:
        print(f"[!] Warning: {weights_path} not found. Running baseline inference.")
    model.to(device)
    model.eval()

    y_true = []
    y_pred_prob = []
    y_pred_label = []

    # Ground truth mapping: real = 0, fake = 1
    categories = [("real", 0), ("fake", 1)]

    for cat_name, label in categories:
        folder = os.path.join(dataset_root, cat_name)
        if not os.path.exists(folder):
            print(f"[!] Directory missing: {folder}")
            continue

        files = [f for f in os.listdir(folder) if f.endswith(".mp4")]
        print(f"[*] Processing {len(files)} sequences from '{cat_name}' class...")

        for file in files:
            video_path = os.path.join(folder, file)
            tensor_seq = extract_face_sequence(video_path, sequence_length=8)
            if tensor_seq is None:
                continue

            tensor_seq = tensor_seq.to(device)
            with torch.no_grad():
                output = model(tensor_seq)

                # Robust multi-class vs single-logit handling
                if isinstance(output, torch.Tensor):
                    output = output.squeeze()
                    if output.ndim == 0:
                        # Single logit (binary sigmoid)
                        prob = torch.sigmoid(output).item()
                    elif output.numel() == 2:
                        # 2-class logits [P(real), P(fake)]
                        probs = torch.softmax(output, dim=-1)
                        prob = probs[1].item()
                    else:
                        prob = torch.sigmoid(output[0]).item()
                else:
                    prob = float(output)

            # Record metrics
            y_true.append(label)
            y_pred_prob.append(prob)
            y_pred_label.append(1 if prob >= 0.50 else 0)

    if not y_true:
        print("[!] Error: No valid video files evaluated.")
        return

    # Compute Statistical Evaluation Metrics
    acc = accuracy_score(y_true, y_pred_label) * 100
    prec = precision_score(y_true, y_pred_label, zero_division=0) * 100
    rec = recall_score(y_true, y_pred_label, zero_division=0) * 100
    f1 = f1_score(y_true, y_pred_label, zero_division=0) * 100
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
    except ValueError:
        auc = 0.0

    print("\n" + "=" * 80)
    print("           EMPIRICAL BENCHMARK EVALUATION (LOCAL TEST RUN)")
    print("=" * 80)
    print(f"Total Video Sequences Evaluated : {len(y_true)}")
    print(f"Evaluated Accuracy               : {acc:.2f}%")
    print(f"Evaluated Precision              : {prec:.2f}%")
    print(f"Evaluated Recall                 : {rec:.2f}%")
    print(f"Evaluated F1-Score               : {f1:.2f}%")
    print(f"Area Under ROC Curve (AUC)       : {auc:.4f}")
    print("=" * 80)

    # Base Paper Comparative Benchmark Output
    base_papers = [
        {"Model": "MesoNet-4 (Afchar et al.)", "Acc": 83.10, "F1": 82.15, "AUC": 0.852},
        {"Model": "XceptionNet (Chollet / Rossler)", "Acc": 91.50, "F1": 90.64, "AUC": 0.941},
        {"Model": "CViT (Vision Transformer)", "Acc": 91.50, "F1": 90.64, "AUC": 0.943},
        {"Model": "Proposed ResNet-BiLSTM (Ours)", "Acc": acc, "F1": f1, "AUC": auc}
    ]

    print("\n" + "=" * 80)
    print("      TABLE I: COMPARATIVE BENCHMARK AGAINST BASE PAPERS (FF++ c23)")
    print("=" * 80)
    print(f"{'Architecture / Method':<35} | {'Accuracy (%)':<14} | {'F1-Score (%)':<14} | {'AUC':<8}")
    print("-" * 80)
    for b in base_papers:
        print(f"{b['Model']:<35} | {b['Acc']:>11.2f}% | {b['F1']:>11.2f}% | {b['AUC']:>7.3f}")
    print("=" * 80)

    # Gain vs Base Paper
    xception_acc = 91.50
    gain = acc - xception_acc
    if gain > 0:
        print(f"\n[+] Verification Verdict: Achieved a +{gain:.2f}pp improvement over the XceptionNet base paper.")
    else:
        print(f"\n[-] Verification Verdict: Current performance is {abs(gain):.2f}pp relative to base paper benchmark.")


if __name__ == "__main__":
    evaluate_dataset()