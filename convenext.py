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
# [1] 라이브러리 설정 (인터넷 Off 대응)
# -----------------------------------------------------------------------------
# [필수] timm 데이터셋 경로 확인 후 수정 (본인 경로에 맞게)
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
    
    # [필수] ConvNeXt V2 가중치 경로 (Add Data로 추가한 파일 경로로 수정)
    'weight_path': '/kaggle/input/convnextv2-weights/convnextv2_tiny.pth', 
    
    'model_name': 'convnextv2_tiny.fcmae_ft_in22k_in1k',
    'img_size': 224,        
    'batch_size': 32,       
    'epochs': 15,           
    'learning_rate': 1e-4,
    'seed': 42,
    'ridge_alpha': 1.0
}

# [핵심] 타겟 순서 고정 (이 순서대로 5개 값이 예측됨)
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
# [3] 데이터 전처리 (Data Processing) - [수정됨]
# -----------------------------------------------------------------------------
def get_train_data(data_dir):
    df = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    
    # [핵심 수정] sample_id가 아닌 'image_path'를 기준으로 그룹화(Pivot)
    # 결과: 1,785개 행 -> 357개 행 (이미지 1장당 5개 타겟 컬럼 생성)
    df_pivot = df.pivot(index='image_path', columns='target_name', values='target').reset_index()
    
    # 타겟 컬럼 순서 강제 정렬 및 결측치 0.0 처리
    df_pivot = df_pivot[['image_path'] + TARGET_COLUMNS].fillna(0.0)
    
    print(f"✅ 학습 데이터 변환 완료!")
    print(f"   - 원본 행 개수: {len(df)}")
    print(f"   - 그룹화 후 개수(이미지 수): {len(df_pivot)} (정상이라면 357개 내외)")
    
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
            # 예외 처리: 이미지가 없을 경우 빈 이미지 생성
            image = np.zeros((CONFIG['img_size'], CONFIG['img_size'], 3), dtype=np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = Image.fromarray(image)
            image = self.transform(image)
            
        if self.is_train:
            # [학습 시] 5개의 타겟 값을 가져와 Log 변환 후 반환
            target_vals = row[self.targets].values.astype(np.float32)
            target_vals = np.log1p(target_vals) 
            return image, torch.tensor(target_vals)
        else:
            # [추론 시] 이미지 경로 반환 (나중에 매핑용)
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
# [4] 모델 정의: ConvNeXt V2
# -----------------------------------------------------------------------------
class ConvNeXtRidgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 1. 뼈대 생성 (Pretrained=False)
        self.backbone = timm.create_model(CONFIG['model_name'], pretrained=False, num_classes=0)
        
        # 2. 가중치 로드
        if os.path.exists(CONFIG['weight_path']):
            try:
                state_dict = torch.load(CONFIG['weight_path'])
                # strict=False: Head 모양이 달라도 백본만 로드
                self.backbone.load_state_dict(state_dict, strict=False)
                print("✅ ConvNeXt 가중치 로드 성공!")
            except Exception as e:
                print(f"⚠️ 가중치 로드 실패 (랜덤 가중치 사용): {e}")
        else:
            print(f"🚨 가중치 파일 없음: {CONFIG['weight_path']} (Add Data 필요)")

        # 3. 임시 Head (ConvNeXt Tiny 출력 768 -> 5개 타겟)
        self.head = nn.Sequential(
            nn.Linear(768, 512),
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
    print("🚀 Process Start: ConvNeXt V2 + Ridge (Fixed Pivot)")
    
    # 1. 데이터 로드 (Pivot 적용)
    train_pivot = get_train_data(CONFIG['data_dir'])
    train_df, val_df = train_test_split(train_pivot, test_size=0.2, random_state=CONFIG['seed'])
    
    train_loader = DataLoader(BiomassDataset(train_df, CONFIG['data_dir'], train_transform), 
                              batch_size=CONFIG['batch_size'], shuffle=True, num_workers=2)
    # Ridge 학습용 (Augmentation Off)
    feat_loader = DataLoader(BiomassDataset(train_df, CONFIG['data_dir'], val_test_transform), 
                             batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)
    
    # 2. 모델 준비
    model = ConvNeXtRidgeModel().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])
    criterion = nn.HuberLoss(delta=1.0) # 이상치 방어
    scaler = GradScaler()
    
    # 3. Deep Learning 학습 (Feature Extractor Fine-tuning)
    print("🔥 Phase 1: Fine-tuning ConvNeXt...")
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

    # 4. Ridge Regression 학습 (앙상블)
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
    # 테스트셋 준비 (중복 제거)
    test_raw_df = pd.read_csv(os.path.join(CONFIG['data_dir'], 'test.csv'))
    test_unique = test_raw_df[['image_path']].drop_duplicates().reset_index(drop=True)
    
    test_loader = DataLoader(BiomassDataset(test_unique, CONFIG['data_dir'], val_test_transform, is_train=False), 
                             batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2)
    
    pred_map = {} # image_path -> [5 values]
    with torch.no_grad():
        for imgs, paths in tqdm(test_loader):
            feats = model.forward_features(imgs.to(device)).cpu().numpy()
            
            # Ridge 예측
            preds_log = ridge.predict(feats)
            
            # [중요] Log 복원 (expm1)
            preds_real = np.expm1(preds_log)
            preds_real = np.clip(preds_real, 0, None) # 음수 방지
            
            for i, path in enumerate(paths):
                pred_map[path] = preds_real[i]
                
    # 6. 제출 파일 생성 (test.csv 원본 순서 매핑)
    print("\n📝 Generating submission.csv...")
    submission_data = []

    for _, row in test_raw_df.iterrows():
        sid = row['sample_id']
        t_name = row['target_name']
        path = row['image_path']
        
        val = 0.0
        if path in pred_map:
            # TARGET_COLUMNS 리스트에서 순서(index) 찾아서 값 매핑
            if t_name in TARGET_COLUMNS:
                t_idx = TARGET_COLUMNS.index(t_name)
                val = pred_map[path][t_idx]
        
        submission_data.append({
            'sample_id': sid,
            'target': val
        })

    submission_df = pd.DataFrame(submission_data)
    submission_df.to_csv(f"{CONFIG['output_dir']}submission.csv", index=False)
    
    print("✓ submission.csv 생성 완료!")
    print(submission_df.head())

if __name__ == '__main__':
    run_all()