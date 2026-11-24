# rt-hmp-pvred

Minimal runtime subset and `BaseProcessor` wrapper of **PVRED** (*A Position-Velocity Recurrent Encoder-Decoder*) for the [**RT-HMP**](https://github.com/MichaelVanuzzo/rt-hmp) framework (`rt_hmp_utils`).

> **Note:** Training, dataset preprocessing, and offline evaluation scripts from the upstream repository have been omitted here to keep this submodule lightweight for real-time inference. For the full upstream codebase, see [hongsong-wang/PVRNN](https://github.com/hongsong-wang/PVRNN).

## Overview

- **Wrapper class:** `real_time/pvred_rt_processor.py` (`PvredProcessor`)
- **Backbone:** `model/seq2seq.py` (`EncodeDecodeModel` + `Encoder_Decoder`)
- **Representation:** Joint rotations (`forward_kinematic_in_process() -> False`), supporting `amass` (`smpl`) and `h36m`
- **Default real-time setup (paper):** 50 input frames (2 s) → 25 predicted frames (1 s) at 25 fps

## Configuration & Pre-trained Weights

Configuration templates for AMASS (SMPL) are provided in `real_time/config_amass_25.yaml` (25 fps) and `real_time/config_amass_60.yaml` (60 fps). Update `checkpoint_dir` and `checkpoint_file` to point to your `.pt` checkpoint.

Pre-trained AMASS weights are **not** distributed via Git. Instructions to request access to the pre-trained weights used in the paper are provided in the main [**RT-HMP repository**](https://github.com/MichaelVanuzzo/rt-hmp).

## Credits & Original Paper

This repository contains model code adapted from [hongsong-wang/PVRNN](https://github.com/hongsong-wang/PVRNN).

If you use PVRED, please cite the original IEEE TIP 2021 paper:

```bibtex
@article{wang2021pvred,
  title     = {PVRED: A Position-Velocity Recurrent Encoder-Decoder for Human Motion Prediction},
  author    = {Wang, Hongsong and Dong, Jian and Cheng, Bin and Feng, Jiashi},
  journal   = {IEEE Transactions on Image Processing},
  volume    = {30},
  pages     = {6096--6106},
  year      = {2021},
  publisher = {IEEE}
}
```

## Citation (RT-HMP)

If you use this real-time integration or the RT-HMP framework, please also cite:

```bibtex
@article{vanuzzo2026rthmp,
  title   = {RT-HMP: A Modular and Extensible Framework for Real-Time Human Motion Prediction},
  author  = {Vanuzzo, Michael and Amadio, Fabio and Guidolin, Mattia and Ivaldi, Serena and Reggiani, Monica},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {11},
  number  = {11},
  pages   = {13207--13214},
  month   = {nov},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3737043}
}
```

## License & Attribution

The upstream repository [hongsong-wang/PVRNN](https://github.com/hongsong-wang/PVRNN) does not specify an explicit open-source license file; the files under `model/` and `utils/torch_utils.py` remain subject to the original authors' academic research terms. The real-time wrapper and configuration templates under `real_time/` developed for RT-HMP are released by Michael Vanuzzo under the MIT License (see [real_time/LICENSE](real_time/LICENSE)).
