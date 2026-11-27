# SpaceFormer

Official implementation of **SpaceFormer: Spatial Position Contextual Semantics Embedding for Multi-View 3D Object Detection**, published in *IEEE Transactions on Intelligent Transportation Systems*, 2026.

> Jiaqi Zhao, Huanfeng Hu, Wen-Liang Du, Yong Zhou, Kunyang Sun, Rui Yao, and Abdulmotaleb El Saddik.
> DOI: [10.1109/TITS.2025.3639680](https://doi.org/10.1109/TITS.2025.3639680)

SpaceFormer improves camera-only multi-view 3D detection with three components:

- **Contextual Visual Prompts Learning**, which injects learnable surrounding context for small and sparse traffic participants.
- **Semantics-guided Depth Estimation**, which uses semantic information to suppress background interference in depth prediction.
- **Spatial Position Embedding**, which combines geometric position and polar spatial cues for more accurate 3D localization.

![SpaceFormer architecture](assets/arch.jpg)

## Results and model zoo

| Backbone | Input size | Epochs | Split | mAP | NDS | Config | Checkpoint |
|---|---:|---:|---|---:|---:|---|---|
| ResNet-101 | 512 × 1408 | 90 | nuScenes val | 49.4 | 58.9 | [config](projects/configs/spaceformer_r101_1408_90e.py) | [CUMT Cloud](https://pan.cumt.edu.cn/share/85b173a3368b5ccef3f73b5d36) |
| V2-99 | 640 × 1600 | 60 | nuScenes test | 55.5 | 62.9 | [config](projects/configs/spaceformer_vov_1600_60e_trainval.py) | [CUMT Cloud](https://pan.cumt.edu.cn/share/85b173a3368b5ccef3f73b5d36) |

The server archive contains a verified V2-99 checkpoint named **SpaceFormer_V2-99_640x1600_iter21096.pth**. Its SHA-256 is:

    3ab6b220955e2fdcbb343c8dcbcf2149d38f606ae227e5b63dc7855b941972b8

## Installation

The recovered training environment used:

- Python 3.8
- PyTorch 1.9.1 + CUDA 11.1
- MMCV 1.6.0
- MMDetection 2.28.2
- MMSegmentation 0.30.0
- MMDetection3D 1.0.0rc6

This repository contains the SpaceFormer plugin and project configs. Install the matching MMDetection3D revision first:

    git clone https://github.com/open-mmlab/mmdetection3d.git
    cd mmdetection3d
    git checkout c9541b0db89498fdea5cafd05b7b17f7b625b858
    pip install -v -e .
    cd ..

Place or link that checkout at **./mmdetection3d**, then install the remaining versions required by your CUDA environment.

## Data preparation

Download nuScenes and arrange the project as follows:

    SpaceFormer/
    ├── data/
    │   └── nuscenes/
    ├── ckpts/
    │   ├── dd3d_det_final.pth
    │   └── cascade_mask_rcnn_r101_fpn_1x_nuim_20201024_134804-45215b1e.pth
    ├── mmdetection3d/
    ├── projects/
    └── tools/

Generate the nuScenes metadata with the MMDetection3D data converter used by this codebase. The released configs expect **./data/nuscenes/**.

## Training

V2-99, 640 × 1600, 8 GPUs:

    bash tools/dist_train.sh \
      projects/configs/spaceformer_vov_1600_60e_trainval.py \
      8 \
      --work-dir work_dirs/spaceformer_vov_1600_60e

ResNet-101, 512 × 1408, 8 GPUs:

    bash tools/dist_train.sh \
      projects/configs/spaceformer_r101_1408_90e.py \
      8 \
      --work-dir work_dirs/spaceformer_r101_1408_90e

## Evaluation

Download a checkpoint from [CUMT Cloud](https://pan.cumt.edu.cn/share/85b173a3368b5ccef3f73b5d36), then run:

    bash tools/dist_test.sh \
      projects/configs/spaceformer_vov_1600_60e_trainval.py \
      /path/to/SpaceFormer_V2-99_640x1600_iter21096.pth \
      8 \
      --eval bbox

    bash tools/dist_test.sh \
      projects/configs/spaceformer_r101_1408_90e.py \
      /path/to/SpaceFormer_ResNet101_512x1408.pth \
      8 \
      --eval bbox

## Code structure

- **projects/mmdet3d_plugin/models/detectors/spaceformer.py**: detector registration and compatibility alias.
- **projects/mmdet3d_plugin/models/utils/contextual_visual_prompt.py**: contextual visual prompt module.
- **projects/mmdet3d_plugin/models/utils/semantics_guided_depth.py**: semantics-guided depth components.
- **projects/mmdet3d_plugin/models/utils/spatial_position_embedding.py**: spatial and polar position embedding.
- **projects/configs/spaceformer_*.py**: released V2-99 and ResNet-101 recipes.

## Citation

    @article{zhao2026spaceformer,
      title={SpaceFormer: Spatial Position Contextual Semantics Embedding for Multi-View 3D Object Detection},
      author={Zhao, Jiaqi and Hu, Huanfeng and Du, Wen-Liang and Zhou, Yong and Sun, Kunyang and Yao, Rui and El Saddik, Abdulmotaleb},
      journal={IEEE Transactions on Intelligent Transportation Systems},
      volume={27},
      number={3},
      pages={3685--3698},
      year={2026},
      doi={10.1109/TITS.2025.3639680}
    }

## Acknowledgements

This implementation builds on OPEN, 3DPPE, StreamPETR, and MMDetection3D. We thank the authors and maintainers of these projects.

## License

Released under the [Apache License 2.0](LICENSE).
