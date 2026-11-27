# ---------------------------------------------
# Copyright (c) OpenMMLab. All rights reserved.
# Modified for FLOPs counting
# ---------------------------------------------

import argparse
import os
import torch
import warnings
import copy
from os import path as osp

import mmcv
from mmcv import Config, DictAction
from mmcv.utils import digit_version, TORCH_VERSION

from mmdet import __version__ as mmdet_version
from mmdet3d import __version__ as mmdet3d_version
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset
from mmdet3d.utils import collect_env, get_root_logger
from mmdet.apis import set_random_seed
from mmseg import __version__ as mmseg_version

try:
    from mmcv.cnn import get_model_complexity_info
except ImportError:
    raise ImportError('Please upgrade mmcv to >0.6.2')

def parse_args():
    parser = argparse.ArgumentParser(description='Get FLOPs of a detector')
    parser.add_argument('config', help='train config file path')
    parser.add_argument(
        '--shape',
        type=int,
        nargs='+',
        default=[256, 704],
        help='input image size (H, W)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    args = parser.parse_args()
    return args


def construct_input(input_shape=(320, 800), T=6, B=1):
    """
    构造 OPEN 模型 forward_test 所需输入
    input_shape: (C, H, W)
    T: 摄像头个数 / 时间步数
    B: batch size
    """
    H, W = input_shape
    C = 3  # RGB

    # img: [T, C, H, W] 或 [B, T, C, H, W]
    img = torch.ones(T, C, H, W).float().cuda()

    # lidar2img, intrinsics, extrinsics: [B, T, 4, 4]
    lidar2img = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(B, T, 1, 1).float().cuda()
    intrinsics = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(B, T, 1, 1).float().cuda()
    extrinsics = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(B, T, 1, 1).float().cuda()

    # timestamp: [B], img_timestamp: [B, T]
    timestamp = torch.zeros(B).float().cuda()
    img_timestamp = torch.zeros(B, T).float().cuda()

    # ego_pose, ego_pose_inv: [B, 4, 4]
    ego_pose = torch.eye(4).unsqueeze(0).repeat(B, 1, 1).float().cuda()
    ego_pose_inv = torch.eye(4).unsqueeze(0).repeat(B, 1, 1).float().cuda()

    # img_feats: [B, T, C_feat, H_feat, W_feat], 这里随便填一个维度
    img_feats = torch.ones(B, T, 256, H // 16, W // 16).float().cuda()

    # prev_exists: [B]
    prev_exists = torch.ones(B).float().cuda()

    # img_metas
    img_metas = [{
        'filename': [f'cam_{i}.jpg' for i in range(T)],
        'ori_shape': (H * 3, W * 2, C, T),
        'img_shape': [(H, W, C)] * T,
        'pad_shape': [(H, W, C)] * T,
        'scale_factor': 1.0,
        'flip': False,
        'box_mode_3d': 0,
        'box_type_3d': None,
        'img_norm_cfg': {'mean': [103.53, 116.28, 123.675],
                         'std': [57.375, 57.12, 58.395],
                         'to_rgb': False},
        'scene_token': 'dummy_scene'
    }]

    return dict(
        img=img,
        lidar2img=lidar2img,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        timestamp=timestamp,
        img_timestamp=img_timestamp,
        ego_pose=ego_pose,
        ego_pose_inv=ego_pose_inv,
        img_feats=img_feats,
        prev_exists=prev_exists,
        img_metas=img_metas,
        rescale=True
    )


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # 处理 plugin (模仿 train.py)
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    if hasattr(cfg, 'plugin') and cfg.plugin:
        import importlib
        if hasattr(cfg, 'plugin_dir'):
            plugin_dir = cfg.plugin_dir
            _module_dir = os.path.dirname(plugin_dir)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            importlib.import_module(_module_path)
        else:
            _module_dir = os.path.dirname(args.config)
            _module_dir = _module_dir.split('/')
            _module_path = _module_dir[0]
            for m in _module_dir[1:]:
                _module_path = _module_path + '.' + m
            importlib.import_module(_module_path)

    # 构建模型
    model = build_model(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg')
    )

    model.init_weights()
    model.cuda()
    model.eval()
    # print(model)
    # forward_dummy 用于 FLOPs 统计
    if hasattr(model, 'forward_dummy'):
        model.forward = model.forward_dummy
    else:
        raise NotImplementedError(
            f'FLOPs counter is not supported for {model.__class__.__name__}'
        )

    # 输入 shape
    if len(args.shape) == 1:
        input_shape = (args.shape[0], args.shape[0])
    elif len(args.shape) == 2:
        input_shape = tuple(args.shape)
    else:
        raise ValueError('Invalid input shape')

    # 计算 FLOPs 和 Params
    flops, params = get_model_complexity_info(
        model, input_shape, input_constructor=construct_input
    )
    split_line = '=' * 30
    print(f'{split_line}\nInput shape: {input_shape}\n'
          f'Flops: {flops}\nParams: {params}\n{split_line}')
    print('!!! Please check if all ops are supported and verify correctness.')


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('fork', force=True)
    main()
