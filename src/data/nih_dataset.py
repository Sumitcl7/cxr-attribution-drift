from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class NIHCXRDataset(Dataset):
    """NIH ChestX-ray14 binary-label dataset using a fixed patient split."""

    def __init__(self, csv_path, image_dir, split, image_size=224):
        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir)

        self.data = pd.read_csv(self.csv_path)
        self.data = self.data[self.data["split"] == split].reset_index(drop=True)

        required = {
            "Image Index", "Finding Labels", "Patient ID",
            "View Position", "split"
        }
        missing = required - set(self.data.columns)
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

        self.labels = (
            self.data["Finding Labels"].str.strip() != "No Finding"
        ).astype("float32").tolist()

        missing_images = [
            name for name in self.data["Image Index"]
            if not (self.image_dir / name).is_file()
        ]
        if missing_images:
            raise FileNotFoundError(
                f"{len(missing_images)} images missing. "
                f"Examples: {missing_images[:5]}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = self.image_dir / row["Image Index"]

        with Image.open(image_path) as image:
            image = image.convert("L")
            image = self.transform(image)

        label = torch.tensor(self.labels[index], dtype=torch.float32)

        return {
            "image": image,
            "label": label,
            "image_name": row["Image Index"],
            "patient_id": int(row["Patient ID"]),
            "view": row["View Position"],
        }
