import os
import time
from pathlib import Path

import open3d as o3d
import numpy as np

import multiprocessing
import jsonargparse

import torch
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from .. import dataloaders, vis
from ..model import SpyroCloudModel 


np.set_printoptions(suppress=True)

def worker_init_fn(*_):
    # os.environ['OPENBLAS_NUM_THREADS'] = '1'
    # os.environ['MKL_NUM_THREADS'] = '1'
    # os.environ['OMP_NUM_THREADS'] = '1'
    pass


def symmetry_vectors(device):

    symm_Rs_list = []
    for i in range(360):
        angle = np.deg2rad(i)
        symm_Rs_list.append(np.array([[np.cos(angle), -np.sin(angle), 0],
                            [np.sin(angle), np.cos(angle), 0],
                            [0, 0, 1]]))
    symm_Rs = torch.tensor(np.array(symm_Rs_list), device=device, dtype=torch.float32)

    symm_Rs_list = []
    for j in [0, 180]:
        angle_reflection = np.deg2rad(j)
        reflection_rotation = np.array([[np.cos(angle_reflection), 0, np.sin(angle_reflection)],
                            [0, 1, 0],
                            [-np.sin(angle_reflection), 0, np.cos(angle_reflection)]])
        for i in range(360):
            angle = np.deg2rad(i)
            symm_Rs_list.append(reflection_rotation @ np.array([[np.cos(angle), -np.sin(angle), 0],
                                [np.sin(angle), np.cos(angle), 0],
                                [0, 0, 1]]))
        symm_Rs_reflection = torch.tensor(np.array(symm_Rs_list), device=device, dtype=torch.float32)
    return symm_Rs, symm_Rs_reflection

def infer(
    spyro_path: str,
    data_path: str,
    obj_idx: int,
    cad_string: str,
    device="cuda:0",
    top_k: int = 512,
    visib_fract: float = 0.1,
    test_index: str = "0,1",
    test_score: bool = False,
    voxel_lookup: bool = True,
    use_normals: bool = False,
    vis_index: int = -1,
    verbose: bool = False,
    compile_model: bool = False,
    amp: bool = False,
):

    device = torch.device(device)

    try:
        test_index_start, test_index_end = (int(value.strip()) for value in test_index.split(",", maxsplit=1))
    except ValueError as exc:
        raise ValueError("test_index must be two comma-separated integers, for example '1,2'") from exc
    if test_index_start < 0 or test_index_end <= test_index_start:
        raise ValueError("test_index must satisfy 0 <= start < end")
    test_dataset_index_list = tuple(range(test_index_start, test_index_end))
    batch_size = 1
    num_workers = 10
    model = SpyroCloudModel.load_eval_freeze(spyro_path, device, compile_model=compile_model)


    if data_path == "3D":
        datafolder = "create_dataset/3d_dataset/"
        training_models = [["0","create_dataset/box.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, center_transform=model.cfg.obj.frame.obj_t_frame, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    elif data_path == "wrs11":
        datafolder = "../wrs11/"
        training_models = [["0","data/21_MBRAC60-2-10.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, center_transform=model.cfg.obj.frame.obj_t_frame, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    elif data_path == "novoz":
        datafolder = "../gpvn/novolog_obj1/"
        training_models = [["7","../novo_binpick/data/asply/216M002.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, center_transform=model.cfg.obj.frame.obj_t_frame, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    elif data_path == "novoa":
        datafolder = "../gpvn/novolog_obj2/"
        training_models = [["8","../novo_binpick/data/asply/216M003.ply"], ["17","../novo_binpick/data/asply/216M003.ply"]]
        test_loader = DataLoader(dataloaders.GPVN_data_engine(model.cfg.n_points, datafolder, training_models, model.cfg.obj.used_radius, center_transform=model.cfg.obj.frame.obj_t_frame, partition='test'),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        )
    else:
        test_loader = DataLoader(dataloaders.Dataloader(idx=obj_idx, radius=model.cfg.obj.used_radius, num_of_points=model.cfg.n_points,
                                                        data_path=data_path,
                                                        visib_fract=visib_fract,
                                                        center_transform=model.cfg.obj.frame.obj_t_frame,
                                                        normals_required=use_normals,
                                                        regular_grid=model.cfg.regular_grid,
                                                        rlast=model.cfg.r_last,
                                                        partition='test', dataset_index_list=test_dataset_index_list),
                                                        num_workers=num_workers, batch_size=batch_size, shuffle=False, drop_last=False,
                                                        worker_init_fn=worker_init_fn,
                                                        persistent_workers=True,
                                                        multiprocessing_context=multiprocessing.get_context("spawn")
                                                        )

    symm_Rs = None
    symm_Rs_reflection = None
    if verbose:
        symm_Rs, symm_Rs_reflection = symmetry_vectors(device)

    index = 0
    rotation_results = []
    reflection_results = []
    confidence_levels = torch.tensor([0.90, 0.95, 0.99], device=device)
    leaf_world_R_obj = None
    leaf_probabilities = None

    with torch.no_grad():
        test_loader_iterator = iter(test_loader)
        warmup_batch = next(test_loader_iterator, None)
        if warmup_batch is not None:
            model.infer(
                warmup_batch["pc_norm"].to(device),
                warmup_batch["pc"].to(device),
                warmup_batch["t_est"].to(device),
                top_k,
                None,
                voxel_lookup=voxel_lookup,
                amp=amp,
            )

        start_time_full = time.time()
        for batch in test_loader_iterator:
            if index != vis_index and vis_index >= 0:
                index += 1
                continue

            print(" ----- New scene -----")

            pc_norm = batch["pc_norm"].to(device)
            pc = batch["pc"].to(device)
            t_est = batch["t_est"].to(device)

            transform = batch["transform"].to(device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start_time = time.time()
            
            spyro_out = model.infer(pc_norm, pc, t_est, top_k, None, voxel_lookup=voxel_lookup, amp=amp)

            if device.type == "cuda":
                torch.cuda.synchronize(device)

            # expected
            expected_world_R_obj = spyro_out.expected_world_R_obj[0].cpu().numpy()
            expected_world_t_obj = spyro_out.expected_world_t_obj[0].cpu().numpy()

            if verbose or not test_score:
                leaf_world_R_obj = spyro_out.leaf_world_R_obj[0].cpu().numpy()
                leaf_probabilities = spyro_out.leaf_probs[0].cpu().numpy()
                print(f"leaf probability sum = {leaf_probabilities.sum().item():.4f}")

                print(
                    f"sqrt(angle variance) = {np.rad2deg(spyro_out.angle_variance[0].sqrt().item()):.2f} deg"
                )
                confidence_levels = torch.tensor([0.90, 0.95, 0.99], device=device)
                R_conf_intervals = spyro_out.expected_R_confidence_interval(confidence_levels[None])[0]
                t_conf_intervals = spyro_out.expected_t_confidence_interval(confidence_levels[None])[0]
                for cl, R_ci, t_ci in zip(confidence_levels, R_conf_intervals, t_conf_intervals):
                    print(
                        f"Confidence interval {cl.item():.2f}: {np.rad2deg(R_ci.item()):.2f} deg, {t_ci.item():.1f} mm"
                    )

                t_channel_conf_intervals = spyro_out.expected_t_channel_confidence_interval(confidence_levels[None])[0]
                R_channel_conf_intervals = spyro_out.expected_R_channel_confidence_interval(confidence_levels[None])[0]
                R_channel_conf_intervals_reflection = spyro_out.expected_R_channel_confidence_interval_reflection(confidence_levels[None])[0]

                # print channel-specific confidence intervals
                for cl, t_ci in zip(confidence_levels, t_channel_conf_intervals):
                    print(
                        f"Translation channel confidence interval {cl.item():.2f}: {t_ci.cpu().numpy()}"
                    )

                for cl, R_ci in zip(confidence_levels, R_channel_conf_intervals):
                    print(
                        f"Rotation channel confidence interval {cl.item():.2f}: {np.rad2deg(R_ci.cpu().numpy()) } deg"
                    )

                for cl, R_ci in zip(confidence_levels, R_channel_conf_intervals_reflection):
                    print(
                        f"Reflection rotation channel confidence interval {cl.item():.2f}: {np.rad2deg(R_ci.cpu().numpy()) } deg"
                    )

            print("Simple inference time: ", time.time() - start_time)

            if verbose:
                print("n_leaves", spyro_out.n_leaves)
                print( "spyro_out.n_leaves_per_recursion:", spyro_out.n_leaves_per_recursion)
                print(spyro_out.get_prob_for_each_recursion().cpu().numpy())

                # Compute confidence intervals when rotating symmetrically around the z-axis
                assert symm_Rs is not None
                R_symm_conf_interval = spyro_out.expected_R_symm_confidence_interval(confidence_levels[None], symm_Rs=symm_Rs)[0]
                print(R_symm_conf_interval)
                for cl, R_ci in zip(confidence_levels, R_symm_conf_interval):
                    print(
                        f"Symmetry-aware confidence interval {cl.item():.2f}: {np.rad2deg(R_ci.item()):.2f} deg"
                    )

                # compute confidence intervals when reflecting and rotating symmetrically around the z-axis
                assert symm_Rs_reflection is not None
                R_symm_conf_interval = spyro_out.expected_R_symm_confidence_interval(confidence_levels[None], symm_Rs=symm_Rs_reflection)[0]
                print(R_symm_conf_interval)
                for cl, R_ci in zip(confidence_levels, R_symm_conf_interval):
                    print(
                        f"Reflection symmetry-aware confidence interval {cl.item():.2f}: {np.rad2deg(R_ci.item()):.2f} deg"
                    )

                print("Complete inference time: ", time.time() - start_time)

            for batch in range(batch_size):
                
                print(" ----- Test results -----")

                transform_test = np.eye(4)
                transform_test[:3, :3] = expected_world_R_obj
                transform_test[:3, 3] = expected_world_t_obj[:3, 0]

                gt_rotation = transform[batch,...].detach().cpu().numpy()[:3,:3]
                gt_translation = transform[batch,...].detach().cpu().numpy()[:3,3]

                angle2gt = np.arccos(np.clip((np.trace(np.dot(transform_test[:3,:3].T, gt_rotation)) - 1) / 2, -1.0, 1.0))

                # get angle distance from each rotation, x, y, z, to the gt rotation
                angle_dists = []
                for i in range(3):
                    pred_dir = transform_test[:3, i]
                    gt_dir = transform[batch,...].detach().cpu().numpy()[:3, i]
                    cos_angle = np.clip(
                        np.dot(pred_dir, gt_dir)
                        / (np.linalg.norm(pred_dir) * np.linalg.norm(gt_dir)),
                        -1.0,
                        1.0,
                    )
                    angle_dists.append(np.arccos(cos_angle))

                print("angle_dists", np.rad2deg(np.array(angle_dists)))

                t_dists = np.abs(transform_test[:3,3] - gt_translation)
                print("t_dists", t_dists)

                t_dist = np.linalg.norm(transform_test[:3,3] - gt_translation)

                print("angle2gt", np.rad2deg(angle2gt))
                print("t_dist", t_dist)

                rotation_results.append(np.rad2deg(np.array(angle2gt)) <= 15)
                reflection_results.append(np.rad2deg(np.array(angle_dists[2])) <= 15)

                if not test_score:
                    # only needed for visualization below, so computed (and synced to cpu) here
                    # rather than unconditionally for every scene
                    scene_info = pc.detach().cpu().numpy()

                    if os.path.isdir("distfig") is False:
                        os.makedirs("distfig")

                    fig = plt.figure(figsize=(8, 12))  # Adjust height to fit 3 subplots
                    vis.scatter_so3(
                        rotations=leaf_world_R_obj,
                        ax=fig.add_subplot(311, projection="mollweide"),
                        rotations_gt=np.array([gt_rotation]),
                        fill_gt=False,
                    )

                    vis.scatter_so3(
                        rotations=leaf_world_R_obj,
                        probabilities=leaf_probabilities,
                        ax=fig.add_subplot(312, projection="mollweide"),
                        rotations_gt=np.array([gt_rotation]),
                        fill_gt=False,
                    )

                    R_sample = np.array([transform_test[:3,:3]])
                    vis.scatter_so3(
                        rotations=R_sample,
                        ax=fig.add_subplot(313, projection="mollweide"),
                        s=50,
                        rotations_gt=np.array([gt_rotation]),
                        fill_gt=False,
                    )
                    plt.savefig('distfig/rot_dist.png', dpi=300, bbox_inches='tight')



                    # visualize the position as the 95% ellipsoid
                    fig = plt.figure(figsize=(8, 8))
                    ax3d: Axes3D = fig.add_subplot(111, projection='3d', computed_zorder=False)

                    # Weighted mean and covariance of translation samples
                    dists = torch.norm(
                        spyro_out.expected_world_t_frame[:, None] - spyro_out.leaf_world_t_frame, dim=2
                    ).squeeze(-1)  # (b, n_leaves)
                    dists, indices_sorting = torch.sort(dists)
                    sorted_probs = spyro_out.leaf_probs.gather(dim=1, index=indices_sorting)  # (b, n_leaves)
                    probs_cumsum = sorted_probs.cumsum(dim=1)  # (b, n_leaves)

                    indices = torch.searchsorted(probs_cumsum, confidence_levels[None], right=True)[0]  # (b, n_levels)
                    indices_sorting_expanded = indices_sorting[:, :, None, None].expand(-1, -1, 3, 1)

                    t_samples = spyro_out.leaf_world_t_obj.gather(dim=1, index=indices_sorting_expanded)[:,:indices[1]].detach().cpu().numpy()  # (N, 3)




                    ax3d.scatter(*t_samples[0,:,:,0].T, color='red', s=5, marker='^', label="95% samples", zorder=1)
                    ax3d.scatter(*gt_translation, color='blue', s=160, label='Ground Truth', zorder=222)
                    ax3d.scatter(*transform_test[:3,3], color='green', s=90, marker='x', label='Expectation', zorder=333)



                    ax3d.set_xlabel('X')
                    ax3d.set_ylabel('Y')
                    ax3d.set_zlabel('Z')
                    ax3d.legend()
                    ax3d.set_title('95% Translation Confidence Ellipsoid')
                    plt.savefig('distfig/pos_dist.png', dpi=300, bbox_inches='tight')

                    # For visualization, load the CAD model and sample points
                    obj_cad = o3d.io.read_triangle_mesh(Path(cad_string))

                    obj_cad.compute_triangle_normals()
                    obj_cad.compute_vertex_normals()

                    tri = np.asarray(obj_cad.triangles)
                    tri_normals = np.asarray(obj_cad.triangle_normals)
                    face_colors = np.clip((tri_normals + 1.0) * 0.5, 0.0, 1.0)

                    vertex_colors = np.zeros((len(obj_cad.vertices), 3), dtype=np.float64)
                    counts = np.zeros((len(obj_cad.vertices), 1), dtype=np.float64)
                    for i, t in enumerate(tri):
                        c = face_colors[i]
                        vertex_colors[t] += c
                        counts[t] += 1.0
                    counts[counts == 0.0] = 1.0
                    vertex_colors = vertex_colors / counts

                    # Slightly transparent-like look in legacy visualizer by blending with white.
                    alpha = 0.75
                    vertex_colors = alpha * vertex_colors + (1.0 - alpha) * 1.0
                    obj_cad.vertex_colors = o3d.utility.Vector3dVector(np.clip(vertex_colors, 0.0, 1.0))
                    
                    obj_cad.transform(transform_test)

                    scene_pc_show = o3d.geometry.PointCloud()
                    scene_pc_show.points = o3d.utility.Vector3dVector(np.array(scene_info[batch])[:, :3])
                    # if np.array(scene_info[batch]).shape[1] > 3:
                    #     normals = np.array(scene_info[batch])[:, 3:6]
                    #     normals_vis = np.clip((normals + 1.0) * 0.5, 0.0, 1.0)
                    #     scene_pc_show.colors = o3d.utility.Vector3dVector(normals_vis)
                    
                    o3d.visualization.draw_geometries([obj_cad, scene_pc_show]) # type: ignore

                    # o3d.visualization.draw_geometries([scene_pc_show]) # type: ignore
                    # o3d.visualization.draw_geometries([obj_cad]) # type: ignore


                    plt.close()

                index += 1
    print(" ----- Overall Test results -----")
    elapsed = time.time() - start_time_full
    per_object = elapsed / index if index else 0.0
    reflection_accuracy = np.mean(reflection_results) * 100 if reflection_results else 0.0
    rotation_accuracy = np.mean(rotation_results) * 100 if rotation_results else 0.0
    print("Total inference time: ", elapsed, " seconds. Per object: ", per_object, " seconds.")
    print(f"Total test samples: {len(reflection_results)} and {len(rotation_results)} / {index}")
    print(f"Reflection Accuracy: {reflection_accuracy:.2f}%")
    print(f"Rotation Accuracy: {rotation_accuracy:.2f}%")

if __name__ == '__main__':
    jsonargparse.auto_cli(infer)
