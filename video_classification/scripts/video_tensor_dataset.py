import cv2
import csv
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset
from torchvision.models.video import R3D_18_Weights

ROOT = Path(__file__).resolve().parents[2]
CLIPS_DIR = ROOT / "video_classification/data/clips"

NUM_FRAMES = 16


class VolleyballDataset(Dataset):

    def __init__(self, split=None, match="match_01"):
        self.samples = []
        self.dataset_dir = CLIPS_DIR / match
        self.csv_path = self.dataset_dir / "dataset.csv"

        # Load samples belonging to the selected split
        with open(self.csv_path, "r", newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                if split is None or row["split"] == split:
                    self.samples.append(row)

        # Preprocessing required by pretrained R3D-18
        self.transform = R3D_18_Weights.DEFAULT.transforms()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        video_path = self.dataset_dir / sample["filename"]
        label = int(sample["label"])

        video = cv2.VideoCapture(str(video_path))
        frames = []

        # Read all frames from the clip
        while True:
            success, frame = video.read()

            if not success:
                break

            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        video.release()

        if not frames:
            raise RuntimeError(f"Could not read {video_path}")

        # Select 16 evenly distributed frames
        indices = np.linspace(
            0, len(frames) - 1, NUM_FRAMES
        ).astype(int)

        selected_frames = [frames[i] for i in indices]

        # Convert frames to a PyTorch tensor
        clip = torch.from_numpy(np.stack(selected_frames))

        # Convert (T, H, W, C) to (T, C, H, W)
        clip = clip.permute(0, 3, 1, 2)

        # Resize, crop and normalize the clip
        clip = self.transform(clip)

        return clip, label


# Test the dataset
if __name__ == "__main__":
    dataset = VolleyballDataset(match="match_01")
    print("Samples:", len(dataset))
    clip, label = dataset[0]
    print("Clip shape:", clip.shape)
    print("Label:", label)
    print("Data type:", clip.dtype)
