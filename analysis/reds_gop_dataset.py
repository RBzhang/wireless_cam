"""Lazy real-reception REDS GOP dataset; requires NumPy and Pillow only.

The GT keyframe represents an *ideal digital keyframe condition*, not a
measured digital wireless receive. Scene IDs are never shared across splits
or pixel rates. There are no model files or pretrained weights in this repo.
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]/"receivedImage"
RATES = (100,200,300,400,500)
SPLITS = {"train": tuple(f"{i:03d}" for i in range(216)),
          "val": tuple(f"{i:03d}" for i in range(216,243)),
          "test": tuple(f"{i:03d}" for i in range(243,270))}


class RealAnalogREDSGOP:
    """Returns 17-frame arrays, indexed by (scene, rate, GOP start).

    The 100-frame scenes yield five nonoverlapping GOPs at starts 0..68;
    the final 15 frames are unused unless a smaller stride is requested.
    Output arrays are float32 [T,1,240,320] on [0,1].
    """
    def __init__(self, split="train", rates=RATES, gop=17, stride=17,
                 root=ROOT, transform=None):
        if split not in SPLITS:raise ValueError(split)
        if gop!=17:raise ValueError("the existing GOP is 17")
        if any(r not in RATES for r in rates):raise ValueError(rates)
        self.root=Path(root);self.transform=transform
        self.index=[(scene,rate,start) for scene in SPLITS[split]
                    for rate in rates for start in range(0,101-gop,stride)]
        self.gop=gop

    def __len__(self):return len(self.index)

    @staticmethod
    def _read(path):
        with Image.open(path) as im:
            a=np.asarray(im.convert("L"),dtype=np.float32)
        if a.shape!=(240,320):raise ValueError(f"bad shape: {path}")
        return a[None]/255.0

    def __getitem__(self,i):
        scene,rate,start=self.index[i]
        paths=[self.root/'GT_320x240'/scene/f'{n:08d}.png'
               for n in range(start,start+self.gop)]
        gt=np.stack([self._read(p) for p in paths])
        rx=np.stack([self._read(self.root/'receive_REDS'/f'{rate}KSPS'/scene/
                                (p.stem+'.bmp')) for p in paths])
        sample=dict(analog_frames=rx,target_frames=gt,
                    ideal_digital_keyframe=gt[0].copy(),
                    keyframe_condition="ideal_GT_not_wireless_digital",
                    scene=scene,rate_ksps=rate,frame_start=start)
        return self.transform(sample) if self.transform else sample


if __name__=='__main__':
    for split in SPLITS:
        d=RealAnalogREDSGOP(split=split)
        print(split,len(d),d[0]['analog_frames'].shape)
