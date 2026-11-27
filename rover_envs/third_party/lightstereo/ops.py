# Adapted from XiandaGuo/OpenStereo, revision 23d71c92e33ad1f80dfc42bf29f5c6a914d38769.
# Original authors and usage terms: see README.md in this directory.
import torch
import torch.nn.functional as F


def correlation_volume(left_feature, right_feature, max_disp):
    b, c, h, w = left_feature.size()
    cost_volume = left_feature.new_zeros(b, max_disp, h, w)
    for i in range(max_disp):
        if i > 0:
            cost_volume[:, i, :, i:] = (left_feature[:, :, :, i:] * right_feature[:, :, :, :-i]).mean(dim=1)
        else:
            cost_volume[:, i, :, :] = (left_feature * right_feature).mean(dim=1)
    cost_volume = cost_volume.contiguous()
    return cost_volume


def disparity_regression(x, maxdisp):
    assert len(x.shape) == 4
    disp_values = torch.arange(0, maxdisp, dtype=x.dtype, device=x.device)
    disp_values = disp_values.view(1, maxdisp, 1, 1)
    return torch.sum(x * disp_values, 1, keepdim=True)


def context_upsample(disp_low, up_weights, scale_factor=4):
    # disp_low [b,1,h,w]
    # up_weights [b,9,4*h,4*w]

    b, c, h, w = disp_low.shape
    disp_unfold = F.unfold(disp_low, kernel_size=3, dilation=1, padding=1)  # [bz, 3x3, hxw]
    disp_unfold = disp_unfold.reshape(b, -1, h, w)  # [bz, 3x3, h, w]
    disp_unfold = F.interpolate(disp_unfold, (h * scale_factor, w * scale_factor), mode='nearest')  # [bz, 3x3, 4h, 4w]
    disp = (disp_unfold * up_weights).sum(1)  # # [bz, 4h, 4w]

    return disp
