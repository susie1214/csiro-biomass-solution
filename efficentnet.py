import sys
import os
import random
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

# -----------------------------------------------------------------------------
# [1] 라이브러리 설정
# -----------------------------------------------------------------------------
# timm 경로 (본인 환경에 맞게 수정)
sys.path.append('/kaggle/input/timm-pytorch-image-models/pytorch-image-models-master')
import timm

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge

# -----------------------------------------------------------------------------
# [2] 설정 (Configuration)
# -----------------------------------------------------------------------------
CONFIG = {
    'data_dir': '/kaggle/input/csiro-biomass/',
    'output_dir': '/kaggle/working/',
    
    # [수정 필수] Add Data로 추가한 EfficientNet 가중치 파일 경로
    # 예시: '/kaggle/input/timm-efficientnet/tf_efficientnet_b0_ns-c0e6a31c.pth'
    'weight_path': '/kaggle/input/efficientnet/efficientnet_weights/tf_efficientnet_b0_ns.pth', 
    
    # EfficientNet B0 (Noisy Student 버전이 성능이 좋습니다)
    'model_name': 'tf_efficientnet_b0_ns',
    
    'img_size': 224,        # EfficientNet B0 기본 크기
    'batch_size': 32,       
    'epochs': 15,           
    'learning_rate': 1e-4,
    'seed': 42,
    'ridge_alpha': 1.0
}

# [핵심] 타겟 순서 고정
TARGET_COLUMNS = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(CONFIG['seed'])

# -----------------------------------------------------------------------------
# [3] 데이터 전처리 (Data Processing) - [완벽한 Pivot 로직]
# -----------------------------------------------------------------------------
def get_train_data(data_dir):
    df = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    
    # [절대 수정 금지] sample_id 버리고 'image_path' 기준으로 묶기
    # 1장의 이미지에 5개의 타겟 값이 정확히 한 행으로 들어갑니다.
    df_pivot = df.pivot(index='image_path', columns='target_name', values='target').reset_index()
    
    # 타겟 컬럼 순서 강제 정렬 및 결측치 처리
    df_pivot = df_pivot[['image_path'] + TARGET_COLUMNS].fillna(0.0)
    
    print(f"✅ 학습 데이터 변환 완료!")
    print(f"   - 그룹화된 이미지 개수: {len(df_pivot)} (약 357개 예상)")
    
    return df_pivot

class BiomassDataset(Dataset):
    def __init__(self, df, data_dir, transform=None, is_train=True):
        self.df = df
        self.data_dir = data_dir
        self.transform = transform
        self.is_train = is_train
        self.targets = TARGET_COLUMNS 

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_dir, row['image_path'])
        
        image = cv2.imread(img_path)
        if image is None: 
            image = np.zeros((CONFIG['img_size'], CONFIG['img_size'], 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = Image.fromarray(image)
            image = self.transform(image)
            
        if self.is_train:
            # [학습 시] Log 변환 (log1p)
            target_vals = row[self.targets].values.astype(np.float32)
            target_vals = np.log1p(target_vals) 
            return image, torch.tensor(target_vals)
        else:
            # [추론 시] 경로 반환
            return image, row['image_path']

# Augmentation
train_transform = transforms.Compose([
    transforms.Resize((CONFIG['img_size'], CONFIG['img_size'])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((CONFIG['img_size'], CONFIG['img_size'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# -----------------------------------------------------------------------------
# [4] 모델 정의: EfficientNet B0 (timm)
# -----------------------------------------------------------------------------
class EfficientNetRidgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 1. 뼈대 생성 (Pretrained=False)
        # num_classes=0 : FC 레이어를 제거하고 Pooling된 특징 벡터만 반환
        self.backbone = timm.create_model(CONFIG['model_name'], pretrained=False, num_classes=0)
        
        # 2. 가중치 수동 로드
        if os.path.exists(CONFIG['weight_path']):
            try:
                state_dict = torch.load(CONFIG['weight_path'])
                self.backbone.load_state_dict(state_dict, strict=False)
                print("✅ EfficientNet 가중치 로드 성공!")
            except Exception as e:
                print(f"⚠️ 가중치 로드 실패 (랜덤 가중치): {e}")
        else:
            print(f"🚨 가중치 파일 없음! 경로 확인: {CONFIG['weight_path']}")

        # 3. 임시 Head (Fine-tuning용)
        # EfficientNet B0의 출력 채널 수는 보통 1280입니다. (num_features로 자동 확인)
        in_features = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 5)
        )

    def forward_features(self, x):
        # 특징 벡터 추출 (Ridge용)
        return self.backbone(x)

    def forward(self, x):
        # 전체 학습용
        feats = self.forward_features(x)
        return self.head(feats)

# -----------------------------------------------------------------------------
# [5] 실행 (학습 -> Ridge -> 제출)
# -----------------------------------------------------------------------------
def run_all():
    print(f"🚀 Process Start: {CONFIG['model_name']} + Ridge")
    
    # 1. 데이터 로드 (Pivot 적용됨)
    train_pivot = get_train_data(CONFIG['data_dir'])
    train_df, val_df = train_test_split(train_pivot, test_size=0.2, random_state=CONFIG['seed'])
    
    train_loader = DataLoader(BiomassDataset(train_df, CONFIG['data_dir'], train_transform), 
                              batch_size=CONFIG['batch_size'], shuffle=True, num_workers=2)
    feat_loader = DataLoader(BiomassDataset(train_df, CONFIG['data_dir'], val_test_transform), 
                             batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)
    
    # 2. 모델 준비
    model = EfficientNetRidgeModel().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])
    criterion = nn.HuberLoss(delta=1.0)
    scaler = GradScaler()
    
    # 3. Deep Learning 학습
    print("🔥 Phase 1: Fine-tuning EfficientNet...")
    for epoch in range(CONFIG['epochs']):
        model.train()
        train_loss = 0
        for imgs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}", leave=False):
            imgs, targets = imgs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            with autocast():
                outputs = model(imgs)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        print(f"  Epoch {epoch+1} Loss: {train_loss/len(train_loader):.4f}")

    # 4. Ridge Regression 학습
    print("\n🌲 Phase 2: Training Ridge...")
    model.eval()
    all_feats = []
    all_targets = []
    with torch.no_grad():
        for imgs, targets in tqdm(feat_loader, desc="Extracting Features"):
            feats = model.forward_features(imgs.to(device))
            all_feats.append(feats.cpu().numpy())
            all_targets.append(targets.numpy())
            
    X_train = np.vstack(all_feats)
    y_train = np.vstack(all_targets)
    
    ridge = Ridge(alpha=CONFIG['ridge_alpha'])
    ridge.fit(X_train, y_train)
    print("✅ Ridge Trained!")
    
    # 5. 추론 (Inference)
    print("\n🚀 Phase 3: Inference...")
    test_raw_df = pd.read_csv(os.path.join(CONFIG['data_dir'], 'test.csv'))
    test_unique = test_raw_df[['image_path']].drop_duplicates().reset_index(drop=True)
    
    test_loader = DataLoader(BiomassDataset(test_unique, CONFIG['data_dir'], val_test_transform, is_train=False), 
                             batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)
    
    pred_map = {} 
    with torch.no_grad():
        for imgs, paths in tqdm(test_loader):
            feats = model.forward_features(imgs.to(device)).cpu().numpy()
            
            preds_log = ridge.predict(feats)
            preds_real = np.expm1(preds_log) # Log 복원
            preds_real = np.clip(preds_real, 0, None)
            
            for i, path in enumerate(paths):
                pred_map[path] = preds_real[i]
                
    # 6. 제출 파일 생성
    print("\n📝 Generating submission.csv...")
    submission_data = []

    for _, row in test_raw_df.iterrows():
        sid = row['sample_id']
        t_name = row['target_name']
        path = row['image_path']
        
        val = 0.0
        if path in pred_map:
            if t_name in TARGET_COLUMNS:
                t_idx = TARGET_COLUMNS.index(t_name)
                val = pred_map[path][t_idx]
        
        submission_data.append({'sample_id': sid, 'target': val})

    submission_df = pd.DataFrame(submission_data)
    submission_df.to_csv(f"{CONFIG['output_dir']}submission.csv", index=False)
    
    print("✓ submission.csv 생성 완료!")
    print(submission_df.head())

if __name__ == '__main__':
    run_all()