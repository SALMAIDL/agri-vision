from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def get_transform(train):
    aug = [T.RandomHorizontalFlip(), T.RandomRotation(15),
           T.ColorJitter(0.2, 0.2)] if train else []
    return T.Compose([T.Resize((224, 224)), *aug,
                      T.ToTensor(), T.Normalize(MEAN, STD)])

class LeafDataset(Dataset):
    def __init__(self, df, root, classes, train=False):
        self.df, self.root = df.reset_index(drop=True), Path(root)
        self.idx = {c: i for i, c in enumerate(classes)}
        self.tf = get_transform(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        with Image.open(self.root / r["path"]) as im:
            x = self.tf(im.convert("RGB"))
        return x, self.idx[r["label"]]

def get_loaders(csv, root, batch=32):
    df = pd.read_csv(csv)
    classes = sorted(df["label"].unique())
    loaders = {}
    for s in ["train", "val", "test"]:
        ds = LeafDataset(df[df.split == s], root, classes, train=(s == "train"))
        loaders[s] = DataLoader(ds, batch_size=batch,
                                shuffle=(s == "train"), num_workers=2)
    return loaders, classes, df
