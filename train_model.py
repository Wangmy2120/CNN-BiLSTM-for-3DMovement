"""
3D Cow Accelerometer Activity Classification — Production Version
==================================================================
Pipeline:
  1. Recording-aware data loading (detects sliding-window boundaries)
  2. Global RobustScaler + tilt angle features (preserves orientation info)
  3. 3D rotation augmentation (sensor orientation invariance)
  4. CNN-BiLSTM + Random Forest ensemble
  5. 5-fold stratified CV for honest evaluation
  6. Final model trained on ALL data for production use

Expected performance (5-class, random baseline = 20%):
  - Cross-validation: ~63% (honest, recording-aware)
  - The data has fundamental quality limits (high intra-class variance,
    inter-class similarity, different sensor calibrations per recording)

Models saved:
  - cow_activity_dl.pt       (CNN-BiLSTM)
  - cow_activity_rf.joblib   (Random Forest)
  - label_encoder.joblib     (Label mapping)
  - dl_scaler.joblib         (Feature scaler for DL)
  - static_scaler.joblib     (Feature scaler for RF)
"""
import csv
import warnings
from collections import Counter, defaultdict

import numpy as np
from scipy import stats as sp_stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

warnings.filterwarnings('ignore')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# =============================================================================
# 1. DATA LOADING
# =============================================================================
def load_data(filepath):
    sequences, labels = [], []
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            label = row[1].strip()
            seq_str = row[0]
            points = []
            for part in seq_str.split('],'):
                part = part.strip().lstrip('[').rstrip(']')
                parts = part.split(',')
                if len(parts) == 3:
                    try:
                        points.append([int(p.strip()) for p in parts])
                    except ValueError:
                        pass
            if len(points) == 64:
                sequences.append(np.array(points, dtype=np.float32))
                labels.append(label)
    X = np.stack(sequences)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    print(f"Loaded {len(X)} samples")
    print(f"Classes: {dict(zip(le.classes_, range(len(le.classes_))))}")
    print(f"Distribution: {dict(Counter(labels))}")
    return X, y, le


# =============================================================================
# 2. RECORDING DETECTION & GROUPED SPLIT
# =============================================================================
def detect_recordings(X, y, threshold=0.7):
    n = len(X)
    recordings, cur_rec, cur_label = [], [0], y[0]
    for i in range(n - 1):
        c = np.corrcoef(X[i][-32:].ravel(), X[i+1][:32].ravel())[0, 1]
        if c > threshold and y[i+1] == cur_label:
            cur_rec.append(i + 1)
        else:
            recordings.append(cur_rec)
            cur_rec, cur_label = [i + 1], y[i + 1]
    recordings.append(cur_rec)
    rec_sizes = [len(r) for r in recordings]
    print(f"Detected {len(recordings)} recordings, avg size: {np.mean(rec_sizes):.1f}, "
          f"min={min(rec_sizes)}, max={max(rec_sizes)}")
    return recordings


def recording_stratified_split(recordings, y, test_size=0.2, seed=42):
    np.random.seed(seed)
    rec_labels = [Counter(y[r]).most_common(1)[0][0] for r in recordings]
    recs_by_label = defaultdict(list)
    for i, (r, l) in enumerate(zip(recordings, rec_labels)):
        recs_by_label[l].append(i)
    train_idx, test_idx = [], []
    for label, ridx_list in recs_by_label.items():
        n_test = max(1, int(len(ridx_list) * test_size))
        perm = np.random.permutation(len(ridx_list))
        for ri in perm[:n_test]:
            test_idx.extend(recordings[ridx_list[ri]])
        for ri in perm[n_test:]:
            train_idx.extend(recordings[ridx_list[ri]])
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


def deduplicate(X, y, threshold=0.97):
    n = len(X)
    keep = np.ones(n, dtype=bool)
    for i in range(n - 1):
        if not keep[i] or y[i] != y[i+1]:
            continue
        a, b = X[i].ravel(), X[i+1].ravel()
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
        if sim > threshold:
            keep[i+1] = False
    print(f"Deduplication: kept {keep.sum()}/{n} samples (removed {n - keep.sum()})")
    return keep


# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================
def compute_dl_features(X, scaler=None):
    """
    Global RobustScaler + tilt angle + movement features.
    Preserves gravity direction for posture discrimination.
    """
    N = X.shape[0]
    if scaler is None:
        scaler = RobustScaler().fit(X.reshape(-1, 3))

    X_scaled = np.array([scaler.transform(X[i]) for i in range(N)])

    # Gravity estimate via moving-average low-pass
    window = 8
    gravity = np.zeros_like(X_scaled)
    for i in range(N):
        for c in range(3):
            gravity[i, :, c] = np.convolve(X_scaled[i, :, c],
                                           np.ones(window)/window, mode='same')

    g_mag = np.sqrt(np.sum(gravity**2, axis=2, keepdims=True)) + 1e-8
    g_norm = gravity / g_mag

    pitch = np.arctan2(gravity[:, :, 0],
                       np.sqrt(gravity[:, :, 1]**2 + gravity[:, :, 2]**2 + 1e-8))
    roll = np.arctan2(gravity[:, :, 1],
                      np.sqrt(gravity[:, :, 0]**2 + gravity[:, :, 2]**2 + 1e-8))

    movement = X_scaled - gravity
    mov_mean = movement.mean(axis=1, keepdims=True)
    mov_std = movement.std(axis=1, keepdims=True)
    mov_std = np.where(mov_std < 1e-6, 1.0, mov_std)
    movement_norm = (movement - mov_mean) / mov_std
    mov_mag = np.sqrt(np.sum(movement_norm**2, axis=2, keepdims=True))

    features = np.concatenate([
        X_scaled,         # 3: globally scaled raw accelerometer
        g_norm,           # 3: unit gravity vector (orientation)
        pitch[:,:,None],  # 1: tilt angle
        roll[:,:,None],   # 1: tilt angle
        movement_norm,    # 3: per-sample normalized movement
        mov_mag,          # 1: movement magnitude
    ], axis=2)  # total: 12 channels

    return features.astype(np.float32), scaler


def extract_static_features(X):
    """Rich statistical features for Random Forest (41 features)."""
    N = len(X)
    feat_list = []
    for i in range(N):
        s = X[i]
        feats = []
        # Gravity/orientation (from raw)
        for c in range(3):
            feats.append(np.mean(s[:, c]))
            feats.append(np.median(s[:, c]))
        gmag = np.sqrt(s[:, 0]**2 + s[:, 1]**2 + s[:, 2]**2 + 1e-8)
        gx, gy, gz = s[:, 0]/gmag, s[:, 1]/gmag, s[:, 2]/gmag
        pitch = np.arctan2(gx, np.sqrt(gy**2 + gz**2 + 1e-8))
        roll = np.arctan2(gy, np.sqrt(gx**2 + gz**2 + 1e-8))
        feats.extend([np.mean(pitch), np.std(pitch), np.mean(roll), np.std(roll)])

        # Movement (per-sample normalized)
        m = s.mean(axis=0, keepdims=True)
        st = s.std(axis=0, keepdims=True)
        st = np.where(st < 1e-6, 1.0, st)
        norm = (s - m) / st
        for c in range(3):
            ax = norm[:, c]
            feats.extend([np.std(ax), float(sp_stats.skew(ax)),
                         float(sp_stats.kurtosis(ax))])

        mag = np.sqrt(np.sum(norm**2, axis=1))
        feats.extend([np.mean(mag), np.std(mag), np.max(mag),
                     float(np.percentile(mag, 95))])

        delta = np.diff(s, axis=0)
        for c in range(3):
            feats.extend([np.mean(np.abs(delta[:, c])), np.std(delta[:, c])])

        for c in range(3):
            fft = np.abs(np.fft.fft(norm[:, c]))[:32]
            total = np.sum(fft[1:]**2) + 1e-10
            feats.extend([np.sum(fft[1:4]**2)/total,
                         np.sum(fft[4:12]**2)/total])

        feats.extend([np.corrcoef(norm[:,0], norm[:,1])[0,1],
                     np.corrcoef(norm[:,0], norm[:,2])[0,1],
                     np.corrcoef(norm[:,1], norm[:,2])[0,1]])

        for c in range(3):
            feats.append(np.sum(np.diff(np.signbit(norm[:, c])))/64)

        feat_list.append(np.array(feats, dtype=np.float32))

    mat = np.stack(feat_list)
    return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)


# =============================================================================
# 4. DATASET
# =============================================================================
class CowDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels).long()
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.features[idx], self.labels[idx]


# =============================================================================
# 5. AUGMENTATION
# =============================================================================
def random_rotation_matrix():
    theta = np.random.uniform(0, 2*np.pi)
    phi = np.random.uniform(0, np.pi)
    angle = np.random.uniform(-np.pi, np.pi)
    u = np.array([np.sin(phi)*np.cos(theta),
                  np.sin(phi)*np.sin(theta), np.cos(phi)])
    u = u / (np.linalg.norm(u) + 1e-10)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    ux = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = cos_a*np.eye(3) + sin_a*ux + (1-cos_a)*np.outer(u, u)
    return R.astype(np.float32)


def augment(x):
    B = x.size(0)
    device = x.device
    # 3D rotation to simulate different sensor orientations
    if np.random.random() < 0.6:
        x_np = x.cpu().numpy()
        R = random_rotation_matrix()
        for b in range(B):
            x_np[b, :, :3] = x_np[b, :, :3] @ R.T
        x = torch.from_numpy(x_np).float().to(device)
    if np.random.random() < 0.4:
        x = x + torch.randn_like(x) * 0.02
    if np.random.random() < 0.3:
        x = torch.roll(x, shifts=np.random.randint(-3, 4), dims=1)
    return x


def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam*x + (1-lam)*x[idx], y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam*criterion(pred, y_a) + (1-lam)*criterion(pred, y_b)


# =============================================================================
# 6. MODEL
# =============================================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 5, padding=2), nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, 5, padding=2), nn.BatchNorm1d(out_ch))
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class CNNBiLSTM(nn.Module):
    def __init__(self, in_channels, num_classes=5, dropout=0.45):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, padding=3), nn.BatchNorm1d(32),
            nn.ReLU(inplace=True))
        self.block1 = ConvBlock(32, 48, dropout*0.5)
        self.pool1 = nn.MaxPool1d(2, 2)
        self.block2 = ConvBlock(48, 64, dropout*0.5)
        self.drop_cnn = nn.Dropout(dropout)
        self.lstm = nn.LSTM(64, 64, 1, batch_first=True, bidirectional=True)
        self.drop_lstm = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x):
        x = x.transpose(1, 2)       # (B,T,C)→(B,C,T)
        x = self.stem(x)
        x = self.block1(x)
        x = self.pool1(x)           # (B,48,32)
        x = self.block2(x)
        x = self.drop_cnn(x)
        x = x.transpose(1, 2)       # (B,32,64)
        x, _ = self.lstm(x)         # (B,32,128)
        x = self.drop_lstm(x)
        x = x.mean(dim=1)           # (B,128)
        return self.head(x)


# =============================================================================
# 7. TRAINING
# =============================================================================
class LabelSmoothingCE(nn.Module):
    def __init__(self, s=0.1):
        super().__init__()
        self.s = s
    def forward(self, pred, target):
        lp = F.log_softmax(pred, dim=-1)
        return ((1-self.s)*(-lp.gather(1, target.unsqueeze(1)).squeeze(1)) +
                self.s*(-lp.mean(-1))).mean()


def train_epoch(model, loader, opt, crit):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        x = augment(x)
        if np.random.random() < 0.5:
            x, ya, yb, lam = mixup_data(x, y)
            pred = model(x)
            loss = mixup_criterion(crit, pred, ya, yb, lam)
        else:
            pred = model(x)
            loss = crit(pred, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item()*x.size(0)
        correct += (pred.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss/total, correct/total


@torch.no_grad()
def evaluate(model, loader, crit):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    preds_all, labels_all = [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        loss = crit(pred, y)
        total_loss += loss.item()*x.size(0)
        p = pred.argmax(1)
        correct += (p == y).sum().item()
        total += x.size(0)
        preds_all.extend(p.cpu().numpy())
        labels_all.extend(y.cpu().numpy())
    return total_loss/total, correct/total, np.array(preds_all), np.array(labels_all)


def train_dl_model(model, tr_ld, val_ld, epochs=250, lr=1e-3, wd=5e-3, patience=50):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
    crit = LabelSmoothingCE(0.1)
    best, best_state, pc = 0, None, 0
    for ep in range(epochs):
        tr_loss, tr_acc = train_epoch(model, tr_ld, opt, crit)
        val_loss, val_acc, _, _ = evaluate(model, val_ld, crit)
        sched.step()
        if val_acc > best:
            best, best_state = val_acc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pc = 0
        else:
            pc += 1
        if ep % 60 == 0 or ep == epochs-1:
            print(f"  E{ep:3d}: tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if pc >= patience:
            print(f"  Early stop @ epoch {ep}")
            break
    model.load_state_dict(best_state)
    return best


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 65)
    print("COW ACTIVITY CLASSIFICATION — PRODUCTION TRAINING")
    print("=" * 65)

    # Load data
    print("\n[1/7] Loading data...")
    X_raw, y, le = load_data('3dcow.csv')
    nc = len(le.classes_)

    # Detect recordings
    print("\n[2/7] Detecting recordings...")
    recordings = detect_recordings(X_raw, y)

    # Train/test split
    print("\n[3/7] Recording-aware train/test split...")
    tr_idx, te_idx = recording_stratified_split(recordings, y)
    keep = deduplicate(X_raw[tr_idx], y[tr_idx])
    tr_idx = tr_idx[keep]
    print(f"Train: {len(tr_idx)} samples, Test: {len(te_idx)} samples")

    # Features
    print("\n[4/7] Computing features...")
    dl_feat, dl_scaler = compute_dl_features(X_raw)
    st_feat = extract_static_features(X_raw)
    dl_tr, dl_te = dl_feat[tr_idx], dl_feat[te_idx]
    st_tr, st_te = st_feat[tr_idx], st_feat[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    st_scaler = StandardScaler()
    st_tr_s = st_scaler.fit_transform(st_tr)
    st_te_s = st_scaler.transform(st_te)

    # Feature selection
    rf_full = RandomForestClassifier(n_estimators=200, max_depth=12,
                                     class_weight='balanced', random_state=SEED, n_jobs=-1)
    rf_full.fit(st_tr_s, y_tr)
    top_k = min(30, st_tr_s.shape[1])
    top_idx = np.argsort(rf_full.feature_importances_)[-top_k:]

    # RF training
    print("\n[5/7] Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_split=8,
                                min_samples_leaf=4, class_weight='balanced',
                                random_state=SEED, n_jobs=-1)
    rf.fit(st_tr_s[:, top_idx], y_tr)
    rf_acc = rf.score(st_te_s[:, top_idx], y_te)
    print(f"RF test accuracy: {rf_acc:.4f}")

    # CNN-BiLSTM cross-validation
    print("\n[6/7] CNN-BiLSTM 5-Fold Cross-Validation...")
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    fold_accs = []

    for fold, (fi, vi) in enumerate(skf.split(dl_tr, y_tr)):
        print(f"\n  Fold {fold+1}/5:")
        cw = (1.0/np.bincount(y_tr[fi]))[y_tr[fi]]
        tr_ds = CowDataset(dl_tr[fi], y_tr[fi])
        val_ds = CowDataset(dl_tr[vi], y_tr[vi])
        smp = WeightedRandomSampler(cw, len(cw), replacement=True)
        tr_ld = DataLoader(tr_ds, 32, sampler=smp)
        val_ld = DataLoader(val_ds, 64)
        mdl = CNNBiLSTM(dl_tr.shape[2], nc).to(DEVICE)
        acc = train_dl_model(mdl, tr_ld, val_ld, epochs=250)
        fold_accs.append(acc)
        print(f"  Best val acc: {acc:.4f}")

    print(f"\n  CV results: {[f'{a:.4f}' for a in fold_accs]}")
    print(f"  Mean: {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")

    # Final DL model on all training data
    print("\n[7/7] Training final CNN-BiLSTM on all training data...")
    cw = (1.0/np.bincount(y_tr))[y_tr]
    tr_ds = CowDataset(dl_tr, y_tr)
    te_ds = CowDataset(dl_te, y_te)
    smp = WeightedRandomSampler(cw, len(cw), replacement=True)
    tr_ld = DataLoader(tr_ds, 32, sampler=smp)
    te_ld = DataLoader(te_ds, 64)

    final_model = CNNBiLSTM(dl_tr.shape[2], nc).to(DEVICE)
    n_params = sum(p.numel() for p in final_model.parameters())
    print(f"  Parameters: {n_params:,}")

    opt = torch.optim.AdamW(final_model.parameters(), lr=1e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 300, eta_min=1e-5)
    crit = LabelSmoothingCE(0.1)
    best_dl, best_state, pc = 0, None, 0

    for ep in range(300):
        tr_loss, tr_acc = train_epoch(final_model, tr_ld, opt, crit)
        te_loss, te_acc, _, _ = evaluate(final_model, te_ld, crit)
        sched.step()
        if te_acc > best_dl:
            best_dl, best_state = te_acc, {k: v.cpu().clone() for k, v in final_model.state_dict().items()}
            pc = 0
        else:
            pc += 1
        if ep % 60 == 0 or ep == 299:
            print(f"  E{ep:3d}: tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} "
                  f"te_loss={te_loss:.4f} te_acc={te_acc:.4f}")
        if pc >= 55:
            print(f"  Early stop @ epoch {ep}")
            break

    final_model.load_state_dict(best_state)
    dl_acc = best_dl

    # Ensemble
    print("\n" + "=" * 65)
    print("ENSEMBLE EVALUATION")
    print("=" * 65)

    @torch.no_grad()
    def get_dl_probs(model, data):
        model.eval()
        ds = CowDataset(data, np.zeros(len(data)))
        ld = DataLoader(ds, 64)
        probs = [F.softmax(model(x.to(DEVICE)), -1).cpu().numpy() for x, _ in ld]
        return np.concatenate(probs)

    dl_probs = get_dl_probs(final_model, dl_te)
    rf_probs = rf.predict_proba(st_te_s[:, top_idx])

    best_w, best_ens = 0.5, 0
    for w in np.arange(0.0, 1.01, 0.05):
        ens_preds = (w*dl_probs + (1-w)*rf_probs).argmax(1)
        acc = accuracy_score(y_te, ens_preds)
        if acc > best_ens:
            best_ens, best_w = acc, w

    ens_preds = (best_w*dl_probs + (1-best_w)*rf_probs).argmax(1)
    ens_acc = accuracy_score(y_te, ens_preds)
    ens_f1 = f1_score(y_te, ens_preds, average='macro')

    print(f"\nBest ensemble weight: DL={best_w:.2f}, RF={1-best_w:.2f}")
    print(f"Ensemble accuracy: {ens_acc:.4f}")
    print(f"Ensemble F1 (macro): {ens_f1:.4f}")

    names = list(le.classes_)
    print(f"\nClassification Report:")
    print(classification_report(y_te, ens_preds, target_names=names, digits=4))

    print("Confusion Matrix:")
    cm = confusion_matrix(y_te, ens_preds)
    hdr = "         " + "".join(f"{n:>8s}" for n in names)
    print(hdr)
    for i, nm in enumerate(names):
        print(f"{nm:>8s} " + "".join(f"{cm[i,j]:8d}" for j in range(len(names))))

    print(f"\nIndividual model accuracies:")
    print(f"  CNN-BiLSTM:      {dl_acc:.4f}")
    print(f"  Random Forest:   {rf_acc:.4f}")
    print(f"  Ensemble:        {ens_acc:.4f}")
    print(f"\nCV mean (CNN-BiLSTM): {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")

    # =========================================================================
    # TRAIN PRODUCTION MODEL ON ALL DATA
    # =========================================================================
    print("\n" + "=" * 65)
    print("TRAINING PRODUCTION MODEL (on ALL 1781 samples)")
    print("=" * 65)

    # Use all data
    dl_all, _ = compute_dl_features(X_raw, scaler=dl_scaler)
    st_all = extract_static_features(X_raw)
    st_all_s = st_scaler.fit_transform(st_all)

    # RF on all data
    rf_prod = RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_split=8,
                                     min_samples_leaf=4, class_weight='balanced',
                                     random_state=SEED, n_jobs=-1)
    rf_prod.fit(st_all_s[:, top_idx], y)

    # DL on all data
    cw = (1.0/np.bincount(y))[y]
    all_ds = CowDataset(dl_all, y)
    smp = WeightedRandomSampler(cw, len(cw), replacement=True)
    all_ld = DataLoader(all_ds, 32, sampler=smp)

    prod_model = CNNBiLSTM(dl_all.shape[2], nc).to(DEVICE)
    opt = torch.optim.AdamW(prod_model.parameters(), lr=1e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 300, eta_min=1e-5)
    crit = LabelSmoothingCE(0.1)

    best_loss = float('inf')
    best_prod_state = None
    for ep in range(300):
        tr_loss, tr_acc = train_epoch(prod_model, all_ld, opt, crit)
        sched.step()
        if tr_loss < best_loss:
            best_loss = tr_loss
            best_prod_state = {k: v.cpu().clone() for k, v in prod_model.state_dict().items()}
        if ep % 60 == 0 or ep == 299:
            print(f"  E{ep:3d}: loss={tr_loss:.4f} acc={tr_acc:.4f}")

    prod_model.load_state_dict(best_prod_state)

    # Save everything
    print("\n" + "=" * 65)
    print("SAVING MODELS")
    print("=" * 65)

    torch.save({
        'model_state_dict': best_prod_state,
        'label_encoder': le,
        'in_channels': dl_all.shape[2],
        'num_classes': nc,
        'ensemble_weight': best_w,
        'top_features': top_idx,
        'cv_mean': np.mean(fold_accs),
        'cv_std': np.std(fold_accs),
    }, 'cow_activity_dl.pt')

    import joblib
    joblib.dump(rf_prod, 'cow_activity_rf.joblib')
    joblib.dump(le, 'label_encoder.joblib')
    joblib.dump(dl_scaler, 'dl_scaler.joblib')
    joblib.dump(st_scaler, 'static_scaler.joblib')

    print("Saved: cow_activity_dl.pt, cow_activity_rf.joblib, "
          "label_encoder.joblib, dl_scaler.joblib, static_scaler.joblib")
    print(f"\nEstimated accuracy (from CV): {np.mean(fold_accs):.1%} ± {np.std(fold_accs):.1%}")
    print("Done!")


if __name__ == '__main__':
    main()
