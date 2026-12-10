#two changed copies of the same x-ray should still look like a match to the model
#only need the basic imports until training starts
import argparse
import glob
import os


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True, help="flat folder of unlabeled X-ray images")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def build_augment_helper(imgsz):
    from torchvision import transforms

    #randomly changes the crop, brightness etc. so the copies aren't exactly alike
    aug = transforms.Compose([
        transforms.RandomResizedCrop(imgsz, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.0, hue=0.0),
        transforms.RandomApply([transforms.GaussianBlur(5)], p=0.5),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])
    return aug


def build_dataset_helper(images_dir, aug):
    from torch.utils.data import Dataset
    from PIL import Image

    #make two views of the same picture
    class FlatImages(Dataset):
        def __init__(self, images_dir):
            self.paths = []
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                pattern = os.path.join(images_dir, "**", ext)
                found = glob.glob(pattern, recursive=True)
                self.paths.extend(found)

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            path = self.paths[i]
            image = Image.open(path).convert("RGB")
            first = aug(image)
            second = aug(image)
            return first, second

    return FlatImages(images_dir)


def build_model_helper():
    import torchvision
    from torch import nn
    from lightly.models.modules import SimCLRProjectionHead

    #turns each image into 128 numbers to compare the two copies
    class SimCLR(nn.Module):
        def __init__(self):
            super().__init__()
            resnet = torchvision.models.resnet18(weights="IMAGENET1K_V1")
            #leave out the layer that guesses the class
            layers = list(resnet.children())
            self.backbone = nn.Sequential(*layers[:-1])
            self.head = SimCLRProjectionHead(512, 512, 128)

        def forward(self, x):
            features = self.backbone(x)
            flat = features.flatten(1)
            return self.head(flat)

    return SimCLR()


def train_helper(model, loader, criterion, opt, dev, epochs):
    #compare the two views before updating the model
    for epoch in range(epochs):
        total = 0.0
        for view0, view1 in loader:
            first = view0.to(dev)
            z0 = model(first)
            second = view1.to(dev)
            z1 = model(second)
            loss = criterion(z0, z1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{epochs}  InfoNCE loss {total / len(loader):.3f}", flush=True)


#sets the image size, batch size and how many times to go through the data
def main():
    args = read_args_helper()

    #imports what we need to train on pairs of images
    import torch
    import torchvision
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    from lightly.loss import NTXentLoss
    from lightly.models.modules import SimCLRProjectionHead

    aug = build_augment_helper(args.imgsz)

    #drops the last incomplete batch so under 128 images could mean 0 batches
    dataset = build_dataset_helper(args.images_dir, aug)
    print(f"{len(dataset)} unlabeled images")
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=2)
    dev = "cpu"
    if torch.cuda.is_available():
        dev = "cuda"
    model = build_model_helper().to(dev)
    criterion = NTXentLoss(temperature=0.5)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_helper(model, loader, criterion, opt, dev, args.epochs)

    #only save the resnet part since we just needed the extra layer for this training
    torch.save(model.backbone.state_dict(), args.out)
    print(f"\nsaved SSL backbone -> {args.out}")
    print("NOTE: loading this ResNet backbone into Ultralytics YOLO is non-trivial (see README).")


#only starts pretraining if run directly
if __name__ == "__main__":
    main()
