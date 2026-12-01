"""Сверить признаки и выходы с исходным кодом DJPEG-torch на случайных JPEG."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from park import ParkNet, features

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="каталог исходного DJPEG-torch")
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    from djpegnet import Djpegnet

    torch.set_num_threads(1)
    torch.manual_seed(31)
    reference = Djpegnet("cpu").eval()
    local = ParkNet().eval()
    types = (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.Linear)
    original = [layer for layer in reference.modules() if isinstance(layer, types)]
    ours = [layer for layer in local.modules() if isinstance(layer, types)]
    for a,b in zip(original,ours,strict=True):
        b.load_state_dict(a.state_dict())
    capture = {}
    def save_input(layer, args):
        capture["hist"] = args[0]
    reference.conv1a.register_forward_pre_hook(save_input)
    max_hist = max_logit = 0
    files = pd.read_csv(ROOT/"data/manifest.csv").sample(12,random_state=15).path
    with torch.inference_mode():
        for path in files:
            with Image.open(ROOT/path) as im:
                pixels = np.array(im.convert("YCbCr"))[:,:,0].copy()
            vector = torch.from_numpy(features(ROOT/path))[None]
            expected = reference(torch.from_numpy(pixels).float()[None,None],vector[:,-64:])
            actual = local(vector)
            max_hist=max(max_hist,(capture["hist"].flatten()-vector[0,:-64]).abs().max().item())
            max_logit=max(max_logit,(expected-actual).abs().max().item())
    result=dict(files=len(files),seed=15,weights_seed=31,commit="9cacb9671c7df85a2d0e006faff3c7d8cb656f26",
                max_hist_error=max_hist,max_logit_error=max_logit)
    print(json.dumps(result,indent=2))
    if max_hist>=1.e-5 or max_logit>=1.e-4:
        raise ValueError("Расхождение с исходной реализацией превышает допуск")

if __name__ == "__main__":
    main()
