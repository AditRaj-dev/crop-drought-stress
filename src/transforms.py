"""Image preprocessing (blueprint section 6)."""
from PIL import Image, ImageOps
from torchvision import transforms as T

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics


def train_tf(size):
    # Mild colour jitter only: strong colour changes would erase yellowing/browning cues.
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05, hue=0.0),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_tf(size):
    return T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])


def load_image(path_or_file):
    """Open an image, fix phone EXIF rotation, convert to RGB."""
    img = Image.open(path_or_file)
    return ImageOps.exif_transpose(img).convert("RGB")
