#!/usr/bin/env python3
"""
Optional SEM template for a latent/observed-score RI-CLPM extension.

This template is not required by the main manuscript pipeline. Install semopy
in a separate environment before running:

    python -m pip install semopy

Then adapt the generated wide data columns to the selected domain and WOMAC
variables. The main manuscript reports a reproducible observed-score
person-mean-centred cross-lagged model, not an unverified latent SEM result.
"""
import pandas as pd
from semopy import Model

wide = pd.read_csv("../analysis_outputs/wide_cesd_womac_for_sem.csv")

model_desc = """
RI_y =~ 1*y0 + 1*y1 + 1*y2 + 1*y3 + 1*y4 + 1*y5 + 1*y6 + 1*y7 + 1*y8
RI_x =~ 1*x0 + 1*x1 + 1*x2 + 1*x3 + 1*x4 + 1*x5 + 1*x6 + 1*x7 + 1*x8

wy0 =~ 1*y0
wy1 =~ 1*y1
wy2 =~ 1*y2
wy3 =~ 1*y3
wy4 =~ 1*y4
wy5 =~ 1*y5
wy6 =~ 1*y6
wy7 =~ 1*y7
wy8 =~ 1*y8
wx0 =~ 1*x0
wx1 =~ 1*x1
wx2 =~ 1*x2
wx3 =~ 1*x3
wx4 =~ 1*x4
wx5 =~ 1*x5
wx6 =~ 1*x6
wx7 =~ 1*x7
wx8 =~ 1*x8

wy1 ~ ay*wy0 + bx*wx0
wy2 ~ ay*wy1 + bx*wx1
wy3 ~ ay*wy2 + bx*wx2
wy4 ~ ay*wy3 + bx*wx3
wy5 ~ ay*wy4 + bx*wx4
wy6 ~ ay*wy5 + bx*wx5
wy7 ~ ay*wy6 + bx*wx6
wy8 ~ ay*wy7 + bx*wx7

wx1 ~ ax*wx0 + by*wy0
wx2 ~ ax*wx1 + by*wy1
wx3 ~ ax*wx2 + by*wy2
wx4 ~ ax*wx3 + by*wy3
wx5 ~ ax*wx4 + by*wy4
wx6 ~ ax*wx5 + by*wy5
wx7 ~ ax*wx6 + by*wy6
wx8 ~ ax*wx7 + by*wy7
"""

model = Model(model_desc)
model.fit(wide)
print(model.inspect())
