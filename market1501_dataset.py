import os
from PIL import Image
import torch
from torch.utils.data import Dataset


class Market1501(Dataset):
    def __init__(self, root, train=True, transform=None):
        folder = "bounding_box_train" if train else "bounding_box_test"
        self.root = os.path.join(root, folder)

        # Load only valid image files
        all_files = os.listdir(self.root)
        self.files = [f for f in all_files if f.endswith((".jpg", ".png", ".jpeg"))]

        self.transform = transform

        # -------------------------
        # Create person ID mapping
        # -------------------------
        pids = sorted(list(set([
            int(f.split("_")[0]) for f in self.files
        ])))
        self.pid_to_label = {pid: i for i, pid in enumerate(pids)}
        self.pids = pids

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_name = self.files[idx]
        img_path = os.path.join(self.root, img_name)

        pid = int(img_name.split("_")[0])
        label = self.pid_to_label[pid]

        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label)
