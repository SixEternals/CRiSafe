#!/usr/bin/env python3
"""Launch BL5 training with the run view replaced by the parameter-matched CNN.

No project file is modified: the encoder class is swapped in memory before the
model is constructed. All other code, data, split, loss and schedule are the
project ones.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)   # repository root
sys.path.insert(0, PROJ)
sys.path.insert(0, HERE)
import models.bl5_dynamic_fusion as fusion
from plain_cnn_encoder import PlainPairCNNEncoder
fusion.LearnableRunEncoder = PlainPairCNNEncoder
import scripts.train_bl5 as trainer

if __name__ == "__main__":
    raise SystemExit(trainer.main())
