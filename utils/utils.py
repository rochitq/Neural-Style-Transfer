

from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import os
from PIL import Image


class ImageFolderDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        super(ImageFolderDataset, self).__init__()
        self.root_dir = root_dir
        self.transform = transform
        self.files = list(os.listdir(root_dir))
        self.files = [f for f in self.files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        Image_path = os.path.join(self.root_dir, self.files[idx])
        image = Image.open(Image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image    

def get_transform(size, crop, final_size):
    transform_list = []
    if crop:
        # resize the short side up to `final_size`, then crop a `final_size` square
        transform_list.append(transforms.Resize(final_size))
        transform_list.append(transforms.RandomCrop(final_size))
    else:
        # no crop: just resize to a square
        transform_list.append(transforms.Resize((final_size, final_size)))
    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)

def adaptive_instance_normalization(content_features, style_features):
     # [batch size, channels, h, w]
    size = content_features.size()
    style_mean, style_std = calc_mean_std(style_features)
    content_mean, content_std = calc_mean_std(content_features)
    normalized_content_features = (content_features - content_mean.expand(size)) / content_std.expand(size)
    return normalized_content_features * style_std.expand(size) + style_mean.expand(size)

def calc_mean_std(features, eps=1e-5):
    size = features.size()
    assert (len(size) == 4) 
    batch_size, channels = size[:2]
    feature_mean = features.view(batch_size, channels, -1).mean(dim=2).view(batch_size, channels, 1, 1)
    feature_var = features.view(batch_size, channels, -1).var(dim=2, unbiased=False) + eps
    feature_std = feature_var.sqrt().view(batch_size, channels, 1, 1) 
    return feature_mean, feature_std