from dataclasses import dataclass
from pathlib import Path
import time
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch import Tensor

import einops
import numpy as np

import torch.nn.functional as F
import pytorch_lightning as pl

from . import rotation_grid, se3_grid, translation_grid, utils
from .obj import SpyroCloudObjectConfig

from .data_extractor import compute_rotation_and_neighbors

from .keymatchnet_model import DGCNN_gpvn_scene

from .pointbert import LoadPointLLMFromBert
from .bertfiles.misc import index_points


# names of the modules that used to live as bare, top-level files/packages
# directly under `src/spyrocloud` before it became a proper `spyrocloud` package
_LEGACY_FLAT_TOP_MODULES = {
    "model", "obj", "frame", "distribution", "dataloaders",
    "keymatchnet_model", "data_extractor", "pointbert", "bertfiles",
    "metadata_saver",
}

@dataclass
class SpyroCloudModelConfig:
    obj: SpyroCloudObjectConfig

    embed_dim: int = 64
    d_ff: int = 256        
    val_top_k: int = 512
    vis_model: str = "pointbert"  # "keymatchnet" or "pointbert", "pointbertcolor", "pointllm"
    position_scale: float = 1e-3

    n_points: int = 4096

    # only relevant for keymatchnet
    n_neighbors: int = 16

    # use regular grid
    regular_grid: bool = True

    # training
    lr: float = 3e-4
    weight_decay: float = 0.0
    n_samples: int = 32
    dropout: float = 0.1
    point_dropout: float = 0.1

    @property
    def n_keypoints(self):
        return len(self.obj.keypoints)

    @property
    def r_last(self):  # last recursion depth index
        return self.obj.recursion_depth - 1

class SpyroCloudModel(pl.LightningModule):
    keypoints: Tensor
    obj_t_frame: Tensor

    def __init__(self, cfg: SpyroCloudModelConfig, device: torch.device):
        super().__init__()
        self.cfg = cfg
        # stores hyperparams for future instantiation
        self.save_hyperparameters(logger=False)

        self.register_buffer("keypoints", torch.tensor(cfg.obj.keypoints, dtype=torch.float).mT)
        self.register_buffer(
            "obj_t_frame",
            torch.tensor(cfg.obj.frame.obj_t_frame).view(3, 1).float(),
            persistent=False,
        )

        if cfg.vis_model == "keymatchnet":
            self.model_backbone = DGCNN_gpvn_scene(cfg.n_neighbors, 1024)
            input_size = 512
        if cfg.vis_model in ["pointbert", "pointbertcolor", "pointllm"]:
            bertfiles_dir = Path(__file__).parent / "bertfiles"
            if cfg.vis_model == "pointbert":
                use_color, point_bert_config_addr = False, bertfiles_dir / "PointTransformer_8192point.yaml"
            elif cfg.vis_model == "pointbertcolor":
                use_color, point_bert_config_addr = True, bertfiles_dir / "ULIP_2_PointBERT_10k_colored_pointclouds.yaml"
            elif cfg.vis_model == "pointbert":
                use_color, point_bert_config_addr = True, bertfiles_dir / "PointTransformer_8192point_2layer.yaml"
            else:
                raise ValueError(f"Unknown vis_model: {cfg.vis_model}")
            self.model_backbone = LoadPointLLMFromBert(point_bert_config_addr=str(point_bert_config_addr), use_color=use_color).point_backbone
            self.model_backbone.use_max_pool = False
            input_size = 384

        self.xyz_fps_batch_tensor = torch.cat(
            [
                self.keypoints,
                torch.ones(
                    1,
                    self.keypoints.shape[1],
                    device=self.keypoints.device,
                    dtype=self.keypoints.dtype,
                ),
            ],
            dim=0,
        ).unsqueeze(0)
        self.xyz_fps_batch_tensor = self.xyz_fps_batch_tensor.to(device, torch.float32)

        for r in range(cfg.obj.recursion_depth):
            self.add_module(f"vis_lin_{r}", nn.Conv1d(input_size, cfg.embed_dim, kernel_size=1))
            setattr(self, f"mlp_{r}", SimpleNN(cfg.embed_dim, cfg.d_ff, cfg.n_keypoints, cfg.point_dropout, cfg.dropout)) #  nn.Sequential(*layers))
            # self.model_head = SimpleNN(cfg.input_size, cfg.input_sample_size, cfg.hidden_size, cfg.n_keypoints, cfg.point_dropout, cfg.dropout)

        for r in range(cfg.obj.recursion_depth):
            # Currently, the full rotation grids are generated on cpu and moved to the model's
            # device. The rotations could be computed on demand to allow deeper pyramids.
            grid = rotation_grid.generate_rotation_grid(recursion_level=r)
            self.register_buffer(
                f"grid_{r}",
                torch.from_numpy(grid),
                persistent=False,
            )

        # we backprop the loss independently per MLP to the output of the vision model, where the
        # grad is summed and then backpropped, to reduce memory usage.
        self.automatic_optimization = False

    def configure_optimizers(self):  # type: ignore
        opt = torch.optim.AdamW(
            self.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            pct_start=0.1,
            final_div_factor=1e2,
            max_lr=self.cfg.lr,
            total_steps=self.trainer.estimated_stepping_batches,  # type: ignore
        )
        return [opt], [dict(scheduler=sched, interval="step")]

    def optimizer(self):
        opt = self.optimizers()
        assert isinstance(opt, torch.optim.AdamW)
        return opt


    def forward_pointbert(self, pc_norm, pc):
        vis_feats, _, center_idx = self.model_backbone(pc_norm) # only xyz, not color or normal vectors
        vis_feats = vis_feats[:, 1:].permute(0, 2, 1)  # (b, c, n)
        pc = index_points(pc, center_idx).transpose(2, 1) # TODO: figure out how to add the correct idx, but after that everything should work
        return vis_feats, pc

    def forward_pc(self, x, pc):
        x = x.permute(0, 2, 1)
        pc = pc.permute(0, 2, 1)
        return self.model_backbone(x, self.device), pc

    @staticmethod
    def compute_center_extent(pc):
        batch_size = pc.size(0)

        # compute max and min of each of the three dimensions of the point cloud, and use that to compute the translation grid frame
        min_max_xyz = torch.stack([torch.min(pc, dim=2)[0], torch.max(pc, dim=2)[0]], dim=1)  # (b, 2, 3)

        # compute center and extent of the point cloud
        center = (min_max_xyz[:, 0] + min_max_xyz[:, 1]) / 2
        extent = (min_max_xyz[:, 1] - min_max_xyz[:, 0]) / 2

        return center, extent

    @staticmethod
    def nearest_point_idx_per_voxel(pc, center, extent, grid_size, device):
        """
        For every cell of a (grid_size, grid_size, grid_size) voxel grid (as built by
        `create_voxel_grid`), find the index of the closest point in `pc` to that cell's center.

        pc: (b, 3, n)
        center, extent: (b, 3), as returned by `create_voxel_grid`
        returns: (b, grid_size, grid_size, grid_size) long tensor of indices into pc's n dimension
        """
        batch_size = pc.size(0)
        pc_t = pc.transpose(1, 2)  # (b, n, 3), cdist expects the feature dim last

        # (i, j, k) index of every cell in the grid
        coords = torch.arange(grid_size, device=device, dtype=pc.dtype)
        ci, cj, ck = torch.meshgrid(coords, coords, coords, indexing='ij')
        cell_idx = torch.stack([ci, cj, ck], dim=-1).reshape(-1, 3)  # (grid_size**3, 3)

        # map cell index -> cell center position in the same space as pc
        # (inverse of the voxel_grid_idx computation in create_voxel_grid)
        cell_centers = (cell_idx.unsqueeze(0) + 0.5 - grid_size / 2) / grid_size * (extent.unsqueeze(1) * 2) + center.unsqueeze(1)  # (b, grid_size**3, 3)

        dists = torch.cdist(cell_centers, pc_t, p=2, compute_mode='use_mm_for_euclid_dist')  # (b, grid_size**3, n)
        nearest_idx = torch.argmin(dists, dim=-1)  # (b, grid_size**3)

        return nearest_idx.view(batch_size, grid_size, grid_size, grid_size)

    @staticmethod
    def lookup_voxel_grid(voxel_grid, center, extent, x_scene, transform_test, xyz_fps_batch_tensor, vis_feats):
        """
        For every cell of a (grid_size, grid_size, grid_size) voxel grid (as built by
        `create_voxel_grid`), find the feature vector of the closest point in `pc` to that cell's center.

        pc: (b, 3, n)
        vis_feats: (b, c, n)
        center, extent: (b, 3), as returned by `create_voxel_grid`
        returns: (b, c, grid_size, grid_size, grid_size) tensor of feature vectors
        """
        # torch.cuda.synchronize(voxel_grid.device)
        # start_time = time.time()

        grid_size = voxel_grid.size(1)

        batch_size = transform_test.size(0)
        rotations = transform_test.size(1)
        n_keypoints = xyz_fps_batch_tensor.size(2)

        feature_vector_length = vis_feats.size(1)

        xyz_fps_batch_tensor_transform = transform_test @ xyz_fps_batch_tensor.unsqueeze(0).tile((batch_size,1,1,1))

        xyz_fps_batch_tensor_transform = xyz_fps_batch_tensor_transform[:,:,:3,:]
        xyz_fps_batch_tensor_transform = xyz_fps_batch_tensor_transform.permute(0, 1, 3, 2)
        xyz_fps_batch_tensor_transform = xyz_fps_batch_tensor_transform.reshape(batch_size, -1, 3)

        # scale by centering and scaling to the voxel grid
        xyz_fps_batch_tensor_transform_scaled = (xyz_fps_batch_tensor_transform - center.unsqueeze(1)) / (extent.unsqueeze(1) * 2) * grid_size + grid_size / 2
        clamped_idx = xyz_fps_batch_tensor_transform_scaled.clamp(0, grid_size - 1).long()  # (b, rotations*n_keypoints, 3)

        # get the feature vectors of the nearest points in the voxel grid
        batch_idx = torch.arange(batch_size, device=voxel_grid.device).unsqueeze(1)  # (b, 1), broadcasts against (b, rotations*n_keypoints)
        voxel_grid_idx = voxel_grid[batch_idx, clamped_idx[:, :, 0], clamped_idx[:, :, 1], clamped_idx[:, :, 2]]  # (b, rotations*n_keypoints)



        # reduce to unique indices
        unique_voxel_grid_idx, inverse_idx = torch.unique(voxel_grid_idx, return_inverse=True, dim=1)


        feature_vectors = vis_feats.gather(2, voxel_grid_idx.unsqueeze(1).expand(-1, feature_vector_length, -1))  # (b, c, rotations*n_keypoints)



        input_batch = feature_vectors.view(batch_size,feature_vector_length,rotations,n_keypoints)
        input_batch = input_batch.permute(0, 2, 1, 3)

        scene_fpi = voxel_grid_idx # .view(batch_size, rotations, n_keypoints)

        new_num_points = scene_fpi.size(1)

        batch_size, num_dims, num_points = x_scene.size()
        output_scene = x_scene.transpose(2, 1).contiguous()
        output_scene = output_scene.view(batch_size*num_points, -1)[scene_fpi, :]
        output_scene = output_scene.view(batch_size, new_num_points, num_dims)
        output_scene = output_scene.permute(0, 2, 1) 

        # import pdb; pdb.set_trace()

        fpi_distance = xyz_fps_batch_tensor_transform.transpose(2, 1).contiguous()[:,:3,:] - output_scene[:,:3,:]

        distance_batch = fpi_distance.view(batch_size,3,rotations,n_keypoints)
        distance_batch = distance_batch.permute(0, 2, 1, 3)

        # torch.cuda.synchronize(voxel_grid.device)
        # end_time = time.time()
        # print("Gather time: ", end_time - start_time)

        return input_batch, distance_batch, unique_voxel_grid_idx

    @torch.no_grad()
    def infer(
        self,
        pc_norm: torch.Tensor,
        pc: torch.Tensor,
        world_t_frame_est: torch.Tensor,
        top_k: int,
        pos_grid_frame: np.ndarray | None = None,
        voxel_lookup: bool = True,
        amp: bool = False,
        ):

        device = self.device
        b = pc.size(0)
        # torch.cuda.synchronize(device)
        # time_start = time.time()

        # The vision backbone (point-cloud transformer + FPS/grouping) dominates per-scene
        # inference cost, so it is the only part run under bf16 autocast when amp=True. The
        # result is cast back to float32 immediately after, so everything downstream (grid
        # construction, MLP heads, and the pose/confidence-interval math) keeps running at
        # full precision, unaffected by this flag.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            if self.cfg.vis_model == "keymatchnet":
                vis_feats, pc = self.forward_pc(pc_norm, pc)
            if self.cfg.vis_model == "pointbert":
                vis_feats, pc = self.forward_pointbert(pc_norm[:, :, :3], pc[:, :, :3])
            if self.cfg.vis_model == "pointbertcolor":
                vis_feats, pc = self.forward_pointbert(pc_norm[:, :, :6], pc[:, :, :6])
        vis_feats = vis_feats.float()


        if voxel_lookup:
            grid_size = 50
            center, extent = self.compute_center_extent(pc)
            # for every voxel cell, index (into pc's n dimension) of the nearest point
            voxel_nearest_point_idx = self.nearest_point_idx_per_voxel(pc, center, extent, grid_size, self.device)


        # torch.cuda.synchronize(device)
        # print("Vision model time: ", time.time() - time_start)


        # import pdb; pdb.set_trace()


        world_R_cam = torch.eye(3, dtype=torch.float32, device=device).repeat(b, 1, 1, 1)
        world_t_cam = torch.zeros(b, 1, 3, 1, dtype=torch.float32, device=device)
        

        if pos_grid_frame is None:
            pos_grid_frame = np.stack([
                translation_grid.get_translation_grid_frame(
                    frame_radius=self.cfg.obj.used_radius,
                    t_frame_est=t,
                    regular=self.cfg.regular_grid,
                )
                for t in utils.as_ndarray(world_t_frame_est)
            ])

        def to_device(x: utils.Array):
            return utils.as_tensor(x).to(device, torch.float32)

        pos_grid_frame = to_device(pos_grid_frame)
        world_R_cam = to_device(world_R_cam)
        world_t_cam = to_device(world_t_cam)

        cam_R_world = world_R_cam.mT
        cam_t_world = -cam_R_world @ world_t_cam


        rot_idxs: list[Tensor] = []
        pos_idxs: list[Tensor] = []
        expand_idxs: list[Tensor] = []
        log_probs: list[Tensor] = []
        log_prob = torch.tensor([])

        # recursion 0
        rot_idx, pos_idx = se3_grid.get_idx_recursion_0(b=b, device=device)
        n = rot_idx.shape[1]
        # we cover all bins at recursion 0, log(sum_prob = 1) = 0
        log_sum_prob_expanded = torch.zeros(b, 1, device=device)

        for r in range(self.cfg.obj.recursion_depth):
            if r > 0:
                # take top k bins
                k = min(top_k, log_prob.shape[1])
                log_prob_expanded, expand_idx = torch.topk(log_prob, k=k, dim=1)  # 2 x (b, k)
                expand_idxs.append(expand_idx)
                log_sum_prob_expanded = torch.logsumexp(
                    log_prob_expanded, dim=1, keepdim=True
                )  # (b, 1)
                rot_idx = rot_idx.gather(1, expand_idx)
                pos_idx = pos_idx[  # TODO: gather here as well?
                    torch.arange(b, device=device).view(b, 1),
                    expand_idx,
                ]
                # and expand them
                rot_idx, pos_idx = se3_grid.expand(rot_idx=rot_idx, pos_idx=pos_idx, flat=True)
                n = rot_idx.shape[1]
            assert rot_idx.shape == (b, n)
            assert pos_idx.shape == (b, n, 3)

            world_R_obj = getattr(self, f"grid_{r}")[rot_idx]

            world_t_obj = translation_grid.grid2pos(
                grid=pos_idx, t_est=world_t_frame_est, grid_frame=pos_grid_frame, r=r + 1
            )

            cam_R_obj = cam_R_world.unsqueeze(2) @ world_R_obj.unsqueeze(1)  # (b, c, n, 3, 3)
            cam_t_obj = cam_R_world.unsqueeze(2) @ world_t_obj.unsqueeze(
                1
            ) + cam_t_world.unsqueeze(2)  # (b, c, n, 3, 1)

            # ---------------------------------------- #
            # Added in SpyroCloud #

            # transform_test_tensor = to_device(np.array([np.eye(4) for _ in range(n*batch_size)])) # (b*n, 4, 4)
            transform_test_tensor = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(n*b, 1, 1) # (b*n, 4, 4)
            transform_test_tensor[:,:3, :3]=cam_R_obj.view(n*b, 3, 3)
            transform_test_tensor[:,:3, 3:4]=cam_t_obj.view(n*b, 3, 1) # * 1000.0 # convert back to mm for the rest of the pipeline
            transform_test_tensor = transform_test_tensor.view(b, n, 4, 4) # (b, n, 4, 4)

            # import pdb; pdb.set_trace()

            # print(batch_size, n)
            # print(self.xyz_fps_batch_tensor.size())

            xyz_fps_batch_tensor_tile = self.xyz_fps_batch_tensor.tile((n,1,1))
            
            vis_feats_reduced = getattr(self, f"vis_lin_{r}")(vis_feats)

            # old method of finding distance of full batch
            # input_batch_fps, distance_batch = compute_rotation_and_neighbors(transform_test_tensor, xyz_fps_batch_tensor_tile, pc, vis_feats_reduced, self.device)

            # TODO: how to add this at runtime?
            if voxel_lookup:
                if r < self.cfg.obj.recursion_depth - 1:
                    input_batch_fps, distance_batch, unique_voxel_grid_idx = self.lookup_voxel_grid(voxel_nearest_point_idx, center, extent, pc, transform_test_tensor, xyz_fps_batch_tensor_tile, vis_feats_reduced)
                else:
                    # old method of finding distance of full batch
                    # input_batch_fps, distance_batch = compute_rotation_and_neighbors(transform_test_tensor, xyz_fps_batch_tensor_tile, pc, vis_feats_reduced, self.device)
                    # reduce pc, vis_feats_reduced by unique_voxel_grid_idx to reduce memory usage
                    pc_reduced = pc.gather(2, unique_voxel_grid_idx.unsqueeze(1).expand(-1, pc.size(1), -1))  # (b, 3, unique_voxel_grid_idx.size(1))
                    vis_feats_reduced_reduced = vis_feats_reduced.gather(2, unique_voxel_grid_idx.unsqueeze(1).expand(-1, vis_feats_reduced.size(1), -1))  # (b, c, unique_voxel_grid_idx.size(1))
                    input_batch_fps, distance_batch = compute_rotation_and_neighbors(transform_test_tensor, xyz_fps_batch_tensor_tile, pc_reduced, vis_feats_reduced_reduced, self.device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    lgts = getattr(self, f"mlp_{r}")(input_batch_fps, distance_batch)
                lgts = lgts.float()
            else:
                num_transforms = transform_test_tensor.size(1)
                lgts = torch.empty((b, num_transforms), dtype=torch.float32, device=device)
                for i in range(0, num_transforms, 2000):
                    end_idx = min(i + 2000, num_transforms)
                    input_batch_fps, distance_batch = compute_rotation_and_neighbors(transform_test_tensor[:, i:end_idx,:,:], xyz_fps_batch_tensor_tile[i:end_idx,:,:], pc, vis_feats_reduced, self.device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                        lgts[:, i:end_idx] = getattr(self, f"mlp_{r}")(input_batch_fps, distance_batch)  # (bbs,) -- implicit cast back to lgts' float32 dtype

            # evaluate expanded poses
            log_prob = (
                torch.log_softmax(
                    lgts,
                    dim=1,
                )
                + log_sum_prob_expanded
            )  # (b, n)

            rot_idxs.append(rot_idx)
            pos_idxs.append(pos_idx)
            log_probs.append(log_prob)

        # Indicate that no idxs from the last recursion are expanded
        expand_idxs.append(torch.empty(b, 0, dtype=torch.long, device=device))

        return se3_grid.PosePyramid(
            world_t_frame_est=world_t_frame_est,
            position_scale=self.cfg.position_scale,
            translation_grid_basis=pos_grid_frame,
            obj_t_frame=self.obj_t_frame,
            rotation_grids=[
                getattr(self, f"grid_{r}") for r in range(self.cfg.obj.recursion_depth)
            ],
            rot_idxs=rot_idxs,
            pos_idxs=pos_idxs,
            log_probs=log_probs,
            expand_idxs=expand_idxs,
        )
        

    def forward_train(self, pc_norm, pc, t_est, pos_grid_frame, t_target, rot_idx_target_rlast):

        bf = 64  # branch factor

        device = self.device

        def to_device(x):
            return utils.as_tensor(x).to(device, torch.float32)

        b, n, _ = pc_norm.size()

        if self.cfg.vis_model == "keymatchnet":
            vis_feats, pc = self.forward_pc(pc_norm, pc)
        if self.cfg.vis_model == "pointbert":
            vis_feats, pc = self.forward_pointbert(pc_norm[:, :, :3], pc)
        if self.cfg.vis_model == "pointbertcolor":
            vis_feats, pc = self.forward_pointbert(pc_norm[:, :, :6], pc)

        vis_feats_ = vis_feats.detach()

        if self.training:
            vis_feats_.requires_grad = True
            self.optimizer().zero_grad()

        pos_grid_frame = to_device(pos_grid_frame)

        # subtract up to one se3 recursion 0 (pos rec. 1) grid spacing
        # TODO: why 0.5?
        t_est = t_est - pos_grid_frame @ torch.rand(b, 3, 1, device=device) * 0.5


        rot_idx, pos_idx = se3_grid.get_idx_recursion_0(b=b, device=device, extended=True)
        n = rot_idx.shape[1]

        pos_idx_target_rlast = translation_grid.pos2grid(
            pos=t_target, t_est=t_est, grid_frame=pos_grid_frame, r=self.cfg.r_last + 1
        )

        losses: list[Tensor] = []
        s = 0
        log_q = torch.tensor([])
        lgts = torch.tensor([])

        for r in range(self.cfg.obj.recursion_depth):

            vis_feats_reduced = getattr(self, f"vis_lin_{r}")(vis_feats_)

            assert rot_idx.shape == (b, n), f"{b=}, {n=})"
            assert pos_idx.shape == (b, n, 3)

            # Concatenate the true (nearest) grid point to the sampled points,
            # to process all of them in parallel.
            # Nearest rotation is found in the dataloader because it's cpu-bound.
            rot_idx_target_r = rot_idx_target_rlast.div(
                8 ** (self.cfg.r_last - r), rounding_mode="trunc"
            )
            rot_idx = torch.cat((rot_idx_target_r.view(b, 1), rot_idx), dim=1)  # (b, 1+n)

            pos_idx_target_r = pos_idx_target_rlast.div(
                2 ** (self.cfg.r_last - r), rounding_mode="trunc"
            )
            pos_idx = torch.cat(
                (pos_idx_target_r.view(b, 1, 3), pos_idx.view(b, n, 3)), dim=1
            )  # (b, 1+n, 3)
            pos = translation_grid.grid2pos(
                grid=pos_idx, t_est=t_est, grid_frame=pos_grid_frame, r=r + 1
            )

            rot = getattr(self, f"grid_{r}")[rot_idx]
            # rot = self.rotation_grid_list[r][rot_idx]

            # import pdb; pdb.set_trace()

            n = rot_idx.shape[1]  # update n after expansion, which can be different at each recursion level
            transform_test_tensor = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(n*b, 1, 1) # (b*n, 4, 4)
            transform_test_tensor[:,:3, :3]=rot.view(n*b, 3, 3)
            transform_test_tensor[:,:3, 3:4]=pos.reshape(n*b, 3, 1) # * 1000.0 # convert back to mm for the rest of the pipeline
            transform_test_tensor = transform_test_tensor.view(b, n, 4, 4) # (b, n, 4, 4)

            xyz_fps_batch_tensor_tile = self.xyz_fps_batch_tensor.tile((n,1,1))
            
            num_transforms = transform_test_tensor.size(1)
            lgts = torch.empty((b, num_transforms), dtype=torch.float32, device=self.device)

            input_batch_fps, distance_batch = compute_rotation_and_neighbors(transform_test_tensor, xyz_fps_batch_tensor_tile, pc, vis_feats_reduced, self.device)
                
            lgts = getattr(self, f"mlp_{r}")(input_batch_fps, distance_batch)  # (bbs,)

            # for debugging, set the closest idx to probability 1 and the rest to 0                
            # lgts = torch.zeros((batch_size, num_transforms, 1), dtype=torch.float32, device=device)
            # lgts[:, closest_idx_per_batch, :] = 1

            # # forward
            # lgts = self.forward_head(
            #     K=K,
            #     vis_feats=vis_feats_,
            #     r=r,
            #     rot=R_offset.unsqueeze(1).mT
            #     @ getattr(self, f"grid_{r}")[rot_idx],  # (b, 1+n, 3, 3),
            #     pos=pos,
            # )  # (b, 1+n)

            # retain lgts for sampling
            lgts_q = lgts[:, 1:].detach()  # (b, n)

            # loss
            if r == 0:
                lgts[:, 1:].sub_(np.log(bf / n))
            else:
                lgts[:, 1:].view(b, s, bf).sub_(log_q.view(b, s, 1))

            loss = F.cross_entropy(
                lgts,
                torch.zeros(b, device=device, dtype=int),
            )
            losses.append(loss.detach())
            if self.training:
                loss.backward()  # backwards to vis_feats_detached

            # samples for next recursion
            if r == 0:
                # sample across all
                log_q, sample_idx = utils.sample_from_lgts(lgts=lgts_q, n=self.cfg.n_samples)
                rot_idx = rot_idx[:, 1:].gather(1, sample_idx)
                pos_idx = pos_idx[:, 1:][
                    torch.arange(b, device=device).view(b, 1), sample_idx
                ]  # (b, s, 3)
            else:
                # sample one per expanded element
                assert s == self.cfg.n_samples
                log_q_, sample_idx = utils.sample_from_lgts(lgts=lgts_q.view(b, s, bf), n=1)
                # sampling probability is recursive
                log_q = log_q + log_q_.view(b, s)
                rot_idx = rot_idx[:, 1:].view(b, s, bf).gather(2, sample_idx).squeeze(2)  # (b, s)
                pos_idx = pos_idx[:, 1:].view(b, s, bf, 3)[
                    torch.arange(b, device=device).view(b, 1),
                    torch.arange(s, device=device).view(1, s),
                    sample_idx.view(b, s),
                ]  # (b, s, 3)

            # expand next recursion
            s = rot_idx.shape[1]
            n = s * bf
            rot_idx, pos_idx = se3_grid.expand(
                rot_idx=rot_idx, pos_idx=pos_idx, flat=True
            )  # (b, s * bf), (b, s * bf, 3)

        if self.training:
            vis_feats.backward(gradient=vis_feats_.grad)
            self.optimizer().step()
            self.lr_schedulers().step()  # type: ignore

        return losses


    def step(self, batch, log_prefix):
        losses = self.forward_train(
            pc_norm=batch["pc_norm"],
            pc=batch["pc"],
            t_est=batch["t_est"],
            pos_grid_frame=batch["t_grid_frame"],
            t_target=batch["t"],
            rot_idx_target_rlast=batch[f"rot_idx_target_{self.cfg.r_last}"][:, 0],
        )
        for r in range(self.cfg.obj.recursion_depth):
            self.log(f"{log_prefix}/loss_{r}", losses[r], add_dataloader_idx=False)
        self.log(
            f"{log_prefix}/loss",
            torch.stack(losses).mean(),
            add_dataloader_idx=False,
        )

    def training_step(self, batch, *_):
        self.step(batch, "train")

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        prefix = f"val_{dataloader_idx}"
        self.step(batch, prefix)
        ll = self.eval_step(batch=batch, top_k=self.cfg.val_top_k)
        for r in range(self.cfg.obj.recursion_depth):
            self.log(f"{prefix}/ll_{r}", ll[..., r].mean(), add_dataloader_idx=False)

    def forward_infer_batch(
        self, batch, top_k: Optional[int] = None,
    ):
        if top_k is None:
            top_k = self.cfg.val_top_k

        return self.infer(
            pc_norm=batch["pc_norm"],
            pc=batch["pc"],
            top_k=top_k,
            world_t_frame_est=batch["t_est"],
            pos_grid_frame=batch["t_grid_frame"],
            # voxel_lookup=True,
            voxel_lookup=False,
        )

    def eval_step(self, batch, top_k=512):

        # import pdb; pdb.set_trace()

        out = self.forward_infer_batch(batch, top_k=top_k)
        _, ll = se3_grid.locate_poses_in_pyramid(
            rot_idxs=out.rot_idxs,
            pos_idxs=out.pos_idxs,
            log_probs=out.log_probs,
            q_rot_idx_rlast=batch[f"rot_idx_target_{self.cfg.r_last}"],
            t_est=batch["t_est"],
            pos_grid_frame=batch["t_grid_frame"],
            q_pos=batch["t"].unsqueeze(1),
            position_scale=self.cfg.position_scale,
        )
        return ll

    @staticmethod
    def load_from_run_id(run_id, device, return_fp=False, compile_model=False):
        # TODO
        ckpt_path = Path("data") / "spyrocloud" / run_id / "checkpoints"
        ckpt_path = list(ckpt_path.glob("*.ckpt"))
        assert len(ckpt_path) == 1
        ckpt_path = ckpt_path[0]
        # Load model with required arguments
        model = SpyroCloudModel.load_from_checkpoint(
            ckpt_path,
            device=device,
            weights_only=False,
        )        
        if compile_model:
            # The vision backbone (point-cloud transformer + farthest-point-sampling/grouping)
            # dominates per-scene inference cost. Compiling it fuses the many small ops in the
            # Python-level FPS loop and the attention blocks into fewer, larger kernels.
            # Applied only here (after the checkpoint is loaded) rather than in __init__, so
            # the saved state_dict keys and training code path are unaffected.
            model.model_backbone = torch.compile(model.model_backbone, dynamic=False)
        if return_fp:
            return model, ckpt_path
        return model

    @classmethod
    def load_eval_freeze(cls, path: str | Path, device, compile_model=False):
        return utils.load_eval_freeze(cls, path, device, compile_model)


class SimpleNN(nn.Module):
    def __init__(self, input_sample_size, hidden_size, n_keypoints=32, point_dropout = 0.0, dropout = 0.0):
        super(SimpleNN, self).__init__()
        
        self.hidden_size = hidden_size
        self.input_sample_size = input_sample_size


        # self.conv11 = nn.Conv1d(input_size, input_sample_size, kernel_size=1, bias=False)

        # self.conv12 = nn.Conv1d(3, input_sample_size, kernel_size=1, bias=False)

        # self.conv2 = nn.Conv1d(input_sample_size*2, input_sample_size, kernel_size=1, bias=False)

        # self.conv2 = nn.Conv1d(input_sample_size*2, input_sample_size, kernel_size=1, bias=False)

        self.point_dropout = nn.Dropout2d(point_dropout)

        self.fc1 = nn.Linear((input_sample_size+3)*n_keypoints, hidden_size)
        self.gelu1 = nn.GELU()
        self.drop_layer1 = nn.Dropout(p=dropout)


        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.gelu2 = nn.GELU()
        self.drop_layer2 = nn.Dropout(p=dropout)


        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.gelu3 = nn.GELU()
        self.drop_layer3 = nn.Dropout(p=dropout)


        self.fcout = nn.Linear(hidden_size, 1)

    def forward(self, x, xfps):
        # print( x.size() )

        batch_size, rotations, features, neighbors = x.size()
        x = x.view(batch_size * rotations, features, neighbors)
        # x = self.conv11(x)


        xfps = xfps.view(batch_size * rotations, 3, neighbors)
        # xfps = self.conv12(xfps)
        x = torch.cat( [x, xfps], 1)

        # x = self.conv2(x)

        x = x.view(batch_size, rotations, self.input_sample_size+3, neighbors)        
        x = einops.rearrange(
            # x, "b e bs pts -> b pts e bs"
            x, "b bs e pts -> b pts e bs"
        )

        x = self.point_dropout(x)
        x = einops.rearrange(
            # x, "b pts e bs -> b e bs pts"
            x, "b pts e bs -> b bs e pts"
        )

        # print(x.size())

        # x = x.view(batch_size, rotations,-1)
        x = x.view(batch_size*rotations,-1)

        # print(x.size())

        x = self.fc1(x)

        # print(x.size())

        x = self.gelu1(x)
        x = self.drop_layer1(x)

        x = self.fc2(x)
        x = self.gelu2(x)
        x = self.drop_layer2(x)

        x = self.fc3(x)
        x = self.gelu3(x)
        x = self.drop_layer3(x)

        x = self.fcout(x)

        x = x.view(batch_size, rotations)

        return x  # Return logits (softmax can be applied externally if needed)
