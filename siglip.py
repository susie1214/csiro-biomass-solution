import sys
import os
import gc
import random
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image

# -----------------------------------------------------------------------------
# [1] 라이브러리 설정
# -----------------------------------------------------------------------------
# timm 경로 추가
sys.path.append('/kaggle/input/timm-pytorch-image-models/pytorch-image-models-master')
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

# HuggingFace & Machine Learning
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor

# -----------------------------------------------------------------------------
# [2] 설정 (Configuration) - [경로 완벽 수정]
# -----------------------------------------------------------------------------
CONFIG = {
    'data_dir': '/kaggle/input/csiro-biomass/',
    'output_dir': '/kaggle/working/',
    
    # 1. ConvNeXt 가중치 경로
    'convnext_weight': '/kaggle/input/convnextv2-base/convnextv2_base.pth',
    
    # 2. SigLIP 경로 (사용자님이 알려주신 실제 경로 반영!)
    # 폴더 안에 config.json, model.safetensors 등이 들어있어야 함
    'siglip_path': '/kaggle/input/google-siglip-so400m-patch14-384/transformers/default/1',
    
    'img_size': 224,
    'batch_size': 32,
    'seed': 42,
    'n_estimators': 1500,
    'learning_rate': 0.03
}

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
# [3] 데이터 전처리 (Pivot)
# -----------------------------------------------------------------------------
def get_data_pivot(data_dir, mode='train'):
    df = pd.read_csv(os.path.join(data_dir, f'{mode}.csv'))
    
    if mode == 'train':
        # 이미지 기준 정렬 (1장 = 1행)
        df_pivot = df.pivot(index='image_path', columns='target_name', values='target').reset_index()
        df_pivot = df_pivot[['image_path'] + TARGET_COLUMNS].fillna(0.0)
        print(f"✅ Train 데이터 정리 완료: {len(df_pivot)}개 이미지")
        return df_pivot
    else:
        df_unique = df[['image_path']].drop_duplicates().reset_index(drop=True)
        print(f"✅ Test 데이터 정리 완료: {len(df_unique)}개 이미지")
        return df_unique

class BiomassDataset(Dataset):
    def __init__(self, df, data_dir):
        self.df = df
        self.data_dir = data_dir
        
    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_dir, row['image_path'])
        
        img = cv2.imread(img_path)
        if img is None: 
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img)
        
        return img_pil

# -----------------------------------------------------------------------------
# [4] 특징 추출 (ConvNeXt + SigLIP)
# -----------------------------------------------------------------------------
def extract_features(df, data_dir):
    print("\n🚀 특징 추출 시작 (GPU 사용)...")
    ds = BiomassDataset(df, data_dir)
    
    # [에러 방지] collate_fn 추가 (PIL 이미지를 리스트로 묶음)
    loader = DataLoader(ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2, collate_fn=lambda x: x)
    
    # === 1. ConvNeXt 특징 ===
    print("🌲 [1/2] ConvNeXt V2 Base (Texture)...")
    model_cnn = timm.create_model('convnextv2_base.fcmae_ft_in22k_in1k', pretrained=False, num_classes=0)
    
    if os.path.exists(CONFIG['convnext_weight']):
        model_cnn.load_state_dict(torch.load(CONFIG['convnext_weight']), strict=False)
        print("   -> ConvNeXt 가중치 로드 성공!")
    else:
        print(f"🚨 [경고] ConvNeXt 파일 없음: {CONFIG['convnext_weight']}")
    
    model_cnn.to(device).eval()
    
    # [오타 수정 완료] resolve_data_config
    config = resolve_data_config(model_cnn.default_cfg, model=model_cnn)
    cnn_transform = create_transform(**config, is_training=False)
    
    cnn_feats = []
    with torch.no_grad():
        for imgs in tqdm(loader, desc="ConvNeXt"):
            # 수동 transform 적용
            batch_imgs = torch.stack([cnn_transform(img) for img in imgs]).to(device)
            feats = model_cnn(batch_imgs)
            cnn_feats.append(feats.cpu().numpy())
            
    del model_cnn
    torch.cuda.empty_cache()
    
    # === 2. SigLIP 특징 ===
    print("👁️ [2/2] SigLIP (Semantic)...")
    try:
        # [핵심] local_files_only=True로 설정하여 로컬 폴더만 바라보게 함
        # 경로가 '/kaggle/input/google-siglip/siglip_model' 이므로 정확함
        siglip = AutoModel.from_pretrained(CONFIG['siglip_path'], local_files_only=True).to(device).eval()
        processor = AutoProcessor.from_pretrained(CONFIG['siglip_path'], local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(CONFIG['siglip_path'], local_files_only=True)
        
        print("   -> SigLIP 모델 로드 성공!")
        
        # 텍스트 정의
        texts = [
            "green grass", "dry yellow grass", "brown dead straw", 
            "clover", "soil", "dense vegetation", "sparse grass"
        ]
        
        inputs_text = tokenizer(texts, padding="max_length", return_tensors="pt").to(device)
        with torch.no_grad():
            text_embeds = siglip.get_text_features(**inputs_text)
            text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
            
        sig_feats = []
        sem_feats = []
        
        with torch.no_grad():
            for imgs in tqdm(loader, desc="SigLIP"):
                inputs = processor(images=imgs, return_tensors="pt").to(device)
                img_embeds = siglip.get_image_features(**inputs)
                img_embeds = img_embeds / img_embeds.norm(p=2, dim=-1, keepdim=True)
                
                sig_feats.append(img_embeds.cpu().numpy())
                
                # 텍스트 유사도
                scores = torch.matmul(img_embeds, text_embeds.t())
                sem_feats.append(scores.cpu().numpy())
                
    except Exception as e:
        print(f"\n🚨 SigLIP 로드 실패 (치명적 오류): {e}")
        # 경로 디버깅용 출력
        print(f"확인된 경로: {CONFIG['siglip_path']}")
        if os.path.exists(CONFIG['siglip_path']):
            print(f"폴더 내용물: {os.listdir(CONFIG['siglip_path'])}")
        else:
            print("폴더가 존재하지 않습니다!")
        raise e
        
    del siglip, processor, tokenizer
    torch.cuda.empty_cache()
    gc.collect()

    # 모든 특징 합치기
    final_X = np.hstack([
        np.vstack(cnn_feats), 
        np.vstack(sig_feats), 
        np.vstack(sem_feats)
    ])
    print(f"✅ 최종 특징 행렬 크기: {final_X.shape}")
    return final_X

# -----------------------------------------------------------------------------
# [5] 실행 및 제출
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    # 1. 학습
    train_df = get_data_pivot(CONFIG['data_dir'], 'train')
    y_train = train_df[TARGET_COLUMNS].values
    
    # 특징 추출
    X_train = extract_features(train_df, CONFIG['data_dir'])
    
    # 2. XGBoost 학습
    print("\n🔥 XGBoost 학습 시작...")
    # MultiOutputRegressor: 5개 타겟 동시 예측
    xgb = MultiOutputRegressor(XGBRegressor(
        n_estimators=CONFIG['n_estimators'],
        learning_rate=CONFIG['learning_rate'],
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method='hist', # 안전하게 hist 모드 사용
        random_state=CONFIG['seed'],
        n_jobs=-1
    ))
    xgb.fit(X_train, y_train)
    print("✅ 학습 완료!")
    
    # 3. 추론
    test_df = get_data_pivot(CONFIG['data_dir'], 'test')
    X_test = extract_features(test_df, CONFIG['data_dir'])
    
    preds = xgb.predict(X_test)
    preds = np.maximum(preds, 0) # 음수 제거
    
    # 4. 제출 파일 생성
    print("\n📝 submission.csv 생성 중...")
    pred_map = {path: pred for path, pred in zip(test_df['image_path'], preds)}
    
    test_raw = pd.read_csv(os.path.join(CONFIG['data_dir'], 'test.csv'))
    submission_rows = []
    
    for _, row in test_raw.iterrows():
        sid = row['sample_id']
        t_name = row['target_name']
        path = row['image_path']
        
        val = 0.0
        if path in pred_map:
            if t_name in TARGET_COLUMNS:
                idx = TARGET_COLUMNS.index(t_name)
                val = pred_map[path][idx]
        
        submission_rows.append({'sample_id': sid, 'target': val})
        
    sub_df = pd.DataFrame(submission_rows)
    sub_df.to_csv(f"{CONFIG['output_dir']}submission.csv", index=False)
    print("✓ 최종 완료! 제출하세요.")
    print(sub_df.head())
