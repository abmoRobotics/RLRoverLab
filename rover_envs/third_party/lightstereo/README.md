# LightStereo inference components

Source: https://github.com/XiandaGuo/OpenStereo/tree/23d71c92e33ad1f80dfc42bf29f5c6a914d38769

LightStereo: Channel Boost Is All You Need for Efficient 2D Cost Aggregation,
ICRA 2025, Xianda Guo, Chenming Zhang, Youmin Zhang, Wenzhao Zheng,
Dujun Nie, Matteo Poggi, and Long Chen.

These files retain the upstream architecture and parameter names. Imports are
local, only the required cost/regression/upsampling operations are included, and
the backbone uses pretrained=False because the complete stereo checkpoint supplies
its weights. No OpenStereo training framework or unrelated models are imported.
For recent timm versions, a fused stem BN/activation replaces the separate act1;
an identity at that position preserves the same computation and parameter names.

## Upstream usage terms

The upstream README states:

> Note: This code is only used for academic purposes; people cannot use this code for anything that might be considered commercial use.

The surrounding RLRoverLab license does not replace these upstream terms.
