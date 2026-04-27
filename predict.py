"""
Inference script for cow activity classification.
Supports single prediction and batch CSV prediction.

Usage:
  python predict.py <csv_file>
  python predict.py --sequence "[x,y,z],...,[x,y,z]"
"""
import sys
import csv
import numpy as np
import torch
import joblib

from train_model import (CNNBiLSTM, compute_dl_features, extract_static_features, DEVICE)


def parse_sequence(seq_str):
    """Parse '[x,y,z], [x,y,z], ...' into (64, 3) numpy array."""
    points = []
    for part in seq_str.split('],'):
        part = part.strip().lstrip('[').rstrip(']')
        parts = part.split(',')
        if len(parts) == 3:
            try:
                points.append([int(p.strip()) for p in parts])
            except ValueError:
                pass
    if len(points) != 64:
        raise ValueError(f"Expected 64 time steps, got {len(points)}")
    return np.array(points, dtype=np.float32)


def load_models():
    """Load trained models and preprocessors."""
    ckpt = torch.load('cow_activity_dl.pt', map_location=DEVICE, weights_only=False)

    dl_model = CNNBiLSTM(
        in_channels=ckpt['in_channels'],
        num_classes=ckpt['num_classes']
    ).to(DEVICE)
    dl_model.load_state_dict(ckpt['model_state_dict'])
    dl_model.eval()

    rf_model = joblib.load('cow_activity_rf.joblib')
    label_encoder = joblib.load('label_encoder.joblib')
    dl_scaler = joblib.load('dl_scaler.joblib')
    static_scaler = joblib.load('static_scaler.joblib')

    ensemble_weight = ckpt.get('ensemble_weight', 0.55)
    top_features = ckpt.get('top_features', None)

    return dl_model, rf_model, label_encoder, dl_scaler, static_scaler, ensemble_weight, top_features


def predict_batch(sequences):
    """Predict activities for a batch of sequences."""
    dl_model, rf_model, le, dl_scaler, st_scaler, ens_w, top_idx = load_models()

    X = np.stack(sequences)  # (N, 64, 3)

    # DL prediction
    dl_feat, _ = compute_dl_features(X, scaler=dl_scaler)
    dl_tensor = torch.from_numpy(dl_feat).to(DEVICE)
    with torch.no_grad():
        dl_logits = dl_model(dl_tensor)
        dl_probs = torch.softmax(dl_logits, dim=-1).cpu().numpy()

    # RF prediction
    st_feat = extract_static_features(X)
    st_feat_s = st_scaler.transform(st_feat)
    if top_idx is not None:
        st_feat_s = st_feat_s[:, top_idx]
    rf_probs = rf_model.predict_proba(st_feat_s)

    # Ensemble
    combined = ens_w * dl_probs + (1 - ens_w) * rf_probs
    preds = combined.argmax(axis=1)
    return [le.classes_[p] for p in preds], combined


if __name__ == '__main__':
    dl_model, rf_model, le, dl_scaler, st_scaler, ens_w, top_idx = load_models()
    print(f"Models loaded. Classes: {list(le.classes_)}")
    print(f"Ensemble weight: DL={ens_w:.2f}, RF={1-ens_w:.2f}")

    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python predict.py <csv_file>")
        print("  python predict.py --sequence \"[x,y,z],...,[x,y,z]\"")
        sys.exit(0)

    if sys.argv[1] == '--sequence':
        seq = parse_sequence(sys.argv[2])
        preds, probs = predict_batch([seq])
        print(f"\nPredicted: {preds[0]}")
        print("Probabilities:")
        for cls_name, prob in sorted(zip(le.classes_, probs[0]), key=lambda x: -x[1]):
            print(f"  {cls_name}: {prob:.4f}")
    else:
        sequences, true_labels = [], []
        with open(sys.argv[1], 'r') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                true_labels.append(row[1].strip() if len(row) > 1 and row[1].strip() else None)
                sequences.append(parse_sequence(row[0]))

        preds, probs = predict_batch(sequences)

        if true_labels and true_labels[0] is not None:
            acc = sum(1 for p, t in zip(preds, true_labels) if p == t) / len(true_labels)
            print(f"\nAccuracy: {acc:.4f} ({sum(1 for p, t in zip(preds, true_labels) if p == t)}/{len(true_labels)})")

        for i, (pred, prob) in enumerate(zip(preds, probs)):
            true_str = f" (true: {true_labels[i]})" if true_labels and true_labels[i] else ""
            print(f"Sample {i}: {pred} | conf={prob.max():.4f}{true_str}")
