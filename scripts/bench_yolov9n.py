#!/usr/bin/env python3
"""Time yolov9n (variant n_d) float training on this machine: python3 scripts/bench_yolov9n.py DATASET_DIR [--input 384x224] [--epochs 2]
DATASET_DIR is a build_model.get_dataset() root (e.g. a 3,000-image slice). Prints the training log tail; img/s is in train/out-bench/log.txt.
torch.compile is disabled: the benchmark must not depend on Triton (ROCm, Pascal)."""
import argparse, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('dataset'); ap.add_argument('--input', default='384x224'); ap.add_argument('--epochs', type=int, default=2)
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--workers', type=int, default=12)
a = ap.parse_args()
os.environ['THINGINO_AI_CLASSES'] = 'person,pet,vehicle'
os.environ['THINGINO_AI_INPUT'] = a.input
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'train')
sys.path[:0] = [here, os.path.join(here, 'qat')]
import torch
torch.compile = lambda f, *x, **k: f
import train
from train import train_float_ogx
out = os.path.join(here, 'out-bench')
print(train.H, train.W, torch.cuda.get_device_name(0), torch.__version__, torch.cuda.get_arch_list())
t = time.time()
train_float_ogx(a.dataset, out, epochs=a.epochs, bs=a.bs, lr=1e-3, workers=a.workers, dev='cuda', arch='yolov9n', init='scratch')
print('wall %.0f s' % (time.time() - t))
print(open(os.path.join(out, 'log.txt')).read()[-900:])
