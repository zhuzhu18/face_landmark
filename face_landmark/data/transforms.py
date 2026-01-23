import cv2
import numpy as np
import torchvision.transforms as tv

def transform_mapping(key, args):
    transform_classes = {
        'resize': Resize,
        'normalize': Normalize,
        'totensor': tv.ToTensor,
        'cvtColor': ConvertColor,
    }

    if key == 'totensor':
        return [transform_classes[key]()]
    elif key == 'resize' and isinstance(args, dict):
        interpolate_maps = {'bilinear': cv2.INTER_LINEAR, 'nearest': cv2.INTER_NEAREST, 'cubic': cv2.INTER_CUBIC}
        interpolation = args.get('interpolation', 'bilinear')
        args['interpolation'] = interpolate_maps[interpolation]
        transform = transform_classes[key]
        return [transform(**args)]
    elif key in transform_classes:
        transform = transform_classes[key]
        return [transform(**args) if isinstance(args, dict) else transform(args)]
    else:
        return []


def _is_pair(x):
    if isinstance(x, (tuple, list)) and len(x) >= 2:
        return True


class Resize(object):
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
    
    def __call__(self, img):
        return cv2.resize(img, *self.args, **self.kwargs)

    def __repr__(self):
        interpolate_str = self.kwargs.get('interpolation', 'bilinear')
        return self.__class__.__name__ + '(size={0}, interpolation={1})'.format(
            self.size, interpolate_str)

class Normalize(object):
    def __init__(self, mean, std):
        if not isinstance(mean, np.ndarray):
            self.mean = np.asarray(mean, dtype=np.float32)
        if not isinstance(std, np.ndarray):
            self.std = np.asarray(std, dtype=np.float32)
        self.mean = self.mean.reshape(1, 1, -1) if self.mean.ndim == 1 else self.mean
        self.std = self.std.reshape(1, 1, -1) if self.std.ndim == 1 else self.std
    
    def __call__(self, img):
        return (img.astype(np.float32) - self.mean) / self.std

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)

class ConvertColor(object):
    def __init__(self, convert_to):
        self.convert_to = convert_to
        self.convert_map = {
            'bgr2rgb': cv2.COLOR_BGR2RGB,
            'bgr2gray': cv2.COLOR_BGR2GRAY,
            'rgb2bgr': cv2.COLOR_RGB2BGR,
            'rgb2gray': cv2.COLOR_RGB2GRAY
        }

    def __call__(self, img):
        return cv2.cvtColor(img, self.convert_map[self.convert_to])

    def __repr__(self):
        return self.__class__.__name__ + '(convert_to={0})'.format(self.convert_to)