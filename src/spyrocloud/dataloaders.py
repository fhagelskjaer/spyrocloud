from pathlib import Path
import open3d as o3d
import numpy as np
import json
import cv2

from torch.utils.data import Dataset
from sklearn.neighbors import KDTree

from . import rotation_grid, translation_grid
from .depth_augmentation import add_depth_image_noise

def pc_center2cp(pc, centroid):
    pc_out = pc.copy()
    pc_out[:, :3] = pc_out[:, :3] - centroid
    return pc_out

def normalize_1d(matrix):
    # Only this is changed to use 2-norm put 2 instead of 1
    # std = np.std(matrix, axis=0)
    std = np.std(matrix)
    matrix = matrix / std
    return matrix, std

def scale_by_radius(matrix, radius):
    matrix[:, :3] = matrix[:, :3] / radius
    return matrix


def load_data(point_cloud_center, img_path, cameraMat, depth_scale, radius, num_of_points, normals_required, depth_image_noise=None, voxel_size=1.0):

        assert point_cloud_center.shape == (3,), "point_cloud_center must be a 3-element vector"
        assert cameraMat.shape == (3, 3), "cameraMat must be a 3x3 matrix"
        assert point_cloud_center[2] > 0, "point_cloud_center depth must be positive"

        depth = cv2.imread(img_path, cv2.IMREAD_ANYDEPTH)
        if depth is None or depth.size == 0:
            raise FileNotFoundError(f"Failed to load depth image from {img_path}")

        im_w, im_h = depth.shape[1], depth.shape[0]

        depth = np.array(depth, np.float64)

        depth_trunc = 2500.0

        depth = depth * depth_scale

        return_depth_scale = 10

        radius_based_on_depth = cameraMat[0,0] * 1.2 * radius / point_cloud_center[2] 

        x = (cameraMat[0, 0] * (point_cloud_center[0] / point_cloud_center[2])) + cameraMat[0, 2]
        y = (cameraMat[1, 1] * (point_cloud_center[1] / point_cloud_center[2])) + cameraMat[1, 2]

        x = int(np.clip(x, 0, im_w - 1))
        y = int(np.clip(y, 0, im_h - 1))

        mask_y = y - radius_based_on_depth
        mask_x = x - radius_based_on_depth

        depth_crop = depth[max(0, int(mask_y)):min(depth.shape[0], int(mask_y+(2*radius_based_on_depth))), max(0, int(mask_x)):min(depth.shape[1], int(mask_x+(2*radius_based_on_depth)))]
   
        if depth_image_noise is not None:
            depth_crop = depth_image_noise(depth=depth_crop)

        if np.sum(np.abs(depth_crop-point_cloud_center[2])<radius) > 200:
            zeros_like_depth = np.zeros((im_h, im_w), dtype=np.float64)
            zeros_like_depth[max(0, int(mask_y)):min(depth.shape[0], int(mask_y+(2*radius_based_on_depth))), max(0, int(mask_x)):min(depth.shape[1], int(mask_x+(2*radius_based_on_depth)))] = depth_crop
            depth = zeros_like_depth

        depth = np.array(depth*return_depth_scale, np.uint16)
        depth_raw = o3d.geometry.Image(depth)


        intrinsic = o3d.camera.PinholeCameraIntrinsic()
        intrinsic.set_intrinsics(im_w, im_h, cameraMat[0,0], cameraMat[1,1], cameraMat[0,2], cameraMat[1,2])
        crop_scene_pointcloud = o3d.geometry.PointCloud.create_from_depth_image(depth_raw, intrinsic, depth_scale=return_depth_scale, depth_trunc=depth_trunc, project_valid_depth_only=True)

        # o3d.visualization.draw_geometries([crop_scene_pointcloud])

        # start_time = time.time()
        
        if normals_required:
            crop_scene_pointcloud = crop_scene_pointcloud.voxel_down_sample(voxel_size) # TODO
            crop_scene_pointcloud.estimate_normals( o3d.geometry.KDTreeSearchParamHybrid(radius=10, max_nn=10), fast_normal_computation=True)
            crop_scene_pointcloud.orient_normals_to_align_with_direction(orientation_reference=np.array([0.0, 0.0, -1.0]))
            new_input_pointcloud = np.concatenate([np.asarray(crop_scene_pointcloud.points), np.asarray(crop_scene_pointcloud.normals)], axis=1)
        else:
            new_input_pointcloud = np.asarray(crop_scene_pointcloud.points)

        # print("Time taken for normals: ", time.time() - start_time) 

        centerTreeFilter = KDTree([point_cloud_center], leaf_size=2)
        distFilter, _ = centerTreeFilter.query(new_input_pointcloud[:, :3], k=1)
        pointlist = new_input_pointcloud[distFilter.flatten() < radius, :]

        if len(pointlist) == 0:
            raise ValueError(f"No points found within radius {radius} of {point_cloud_center}")

        pointlist = pointlist[np.random.randint(0, len(pointlist), size=num_of_points)]

        point_array = np.array(pointlist)[:num_of_points, :]

        # sphere_scene_pointcloud = o3d.geometry.PointCloud()
        # sphere_scene_pointcloud.points = o3d.utility.Vector3dVector(point_array[:,:3])
        # sphere_scene_pointcloud.normals = o3d.utility.Vector3dVector(point_array[:,3:])
        # o3d.visualization.draw_geometries([sphere_scene_pointcloud], point_show_normal=True) 

        data = pc_center2cp(point_array, point_cloud_center)  # point_array[:NUM_POINT,:6]
        # data, std_data = normalize_1d(data)
        data = scale_by_radius(data, radius)

        return data, point_array




def load_data_crop(point_cloud_center, img_path, cameraMat, depth_scale, radius, num_of_points, normals_required, depth_image_noise=None, voxel_size=1.0):

        assert point_cloud_center.shape == (3,), "point_cloud_center must be a 3-element vector"
        assert cameraMat.shape == (3, 3), "cameraMat must be a 3x3 matrix"
        assert point_cloud_center[2] > 0, "point_cloud_center depth must be positive"

        depth = cv2.imread(img_path, cv2.IMREAD_ANYDEPTH)
        if depth is None or depth.size == 0:
            raise FileNotFoundError(f"Failed to load depth image from {img_path}")

        im_w, im_h = depth.shape[1], depth.shape[0]

        depth = np.array(depth, np.float64)

        depth_trunc = 2500.0

        depth = depth * depth_scale

        return_depth_scale = 10

        radius_based_on_depth = cameraMat[0,0] * radius / point_cloud_center[2] 

        x = (cameraMat[0, 0] * (point_cloud_center[0] / point_cloud_center[2])) + cameraMat[0, 2]
        y = (cameraMat[1, 1] * (point_cloud_center[1] / point_cloud_center[2])) + cameraMat[1, 2]

        x = int(np.clip(x, 0, im_w - 1))
        y = int(np.clip(y, 0, im_h - 1))

        mask_y = y - radius_based_on_depth
        mask_x = x - radius_based_on_depth

        depth_crop = depth[max(0, int(mask_y)):min(depth.shape[0], int(mask_y+(2*radius_based_on_depth))), max(0, int(mask_x)):min(depth.shape[1], int(mask_x+(2*radius_based_on_depth)))]
   
        if depth_image_noise is not None:
            depth_crop = depth_image_noise(depth=depth_crop)

        if np.sum(np.abs(depth_crop-point_cloud_center[2])<radius*5) > 200:
            zeros_like_depth = np.zeros((im_h, im_w), dtype=np.float64)
            zeros_like_depth[max(0, int(mask_y)):min(depth.shape[0], int(mask_y+(2*radius_based_on_depth))), max(0, int(mask_x)):min(depth.shape[1], int(mask_x+(2*radius_based_on_depth)))] = depth_crop
            depth = zeros_like_depth

        depth = np.array(depth*return_depth_scale, np.uint16)
        depth_raw = o3d.geometry.Image(depth)

        intrinsic = o3d.camera.PinholeCameraIntrinsic()
        intrinsic.set_intrinsics(im_w, im_h, cameraMat[0,0], cameraMat[1,1], cameraMat[0,2], cameraMat[1,2])
        crop_scene_pointcloud = o3d.geometry.PointCloud.create_from_depth_image(depth_raw, intrinsic, depth_scale=return_depth_scale, depth_trunc=depth_trunc, project_valid_depth_only=True)

        # crop all points further than 5*radius from the estimated center
        dist_from_center = np.linalg.norm(np.asarray(crop_scene_pointcloud.points) - point_cloud_center[:3], axis=1)
        crop_scene_pointcloud = crop_scene_pointcloud.select_by_index(
            np.where(dist_from_center < 5 * radius)[0].tolist()
        )


        # o3d.visualization.draw_geometries([crop_scene_pointcloud])

        # start_time = time.time()
        
        if normals_required:
            crop_scene_pointcloud = crop_scene_pointcloud.voxel_down_sample(voxel_size) # TODO
            crop_scene_pointcloud.estimate_normals( o3d.geometry.KDTreeSearchParamHybrid(radius=10, max_nn=10), fast_normal_computation=True)
            crop_scene_pointcloud.orient_normals_to_align_with_direction(orientation_reference=np.array([0.0, 0.0, -1.0]))
            new_input_pointcloud = np.concatenate([np.asarray(crop_scene_pointcloud.points), np.asarray(crop_scene_pointcloud.normals)], axis=1)
        else:
            new_input_pointcloud = np.asarray(crop_scene_pointcloud.points)

        # print("Time taken for normals: ", time.time() - start_time) 

        # centerTreeFilter = KDTree([point_cloud_center], leaf_size=2)
        # distFilter, indeciesFilter = centerTreeFilter.query(new_input_pointcloud[:, :3], k=1)
        # pointlist = new_input_pointcloud[distFilter.flatten() < radius, :]

        # if len(pointlist) == 0:
        #     pointlist = new_input_pointcloud

        if len(new_input_pointcloud) == 0:
            raise ValueError(f"No point cloud points found within 5 * radius {5 * radius} of {point_cloud_center}")

        pointlist = new_input_pointcloud[np.random.randint(0, len(new_input_pointcloud), size=num_of_points)]

        point_array = np.array(pointlist)[:num_of_points, :]

        # sphere_scene_pointcloud = o3d.geometry.PointCloud()
        # sphere_scene_pointcloud.points = o3d.utility.Vector3dVector(point_array[:,:3])
        # sphere_scene_pointcloud.normals = o3d.utility.Vector3dVector(point_array[:,3:])
        # o3d.visualization.draw_geometries([sphere_scene_pointcloud], point_show_normal=True) 

        data = pc_center2cp(point_array, point_cloud_center)  # point_array[:NUM_POINT,:6]
        # data, std_data = normalize_1d(data)
        data = scale_by_radius(data, radius)

        return data, point_array



def gtreadvis(idx, gty, gty_info, dataset_index, required_visib_fract):
    gt_poses = []
    for key in gty.keys():
        # tempPoseList = []
        for i in range( len( gty[key] )):
            point = gty[key][i]['cam_t_m2c']
            rot = np.array( gty[key][i]['cam_R_m2c'] ).reshape( (3,3) )
            if( gty[key][i]['obj_id'] == idx):
                if gty_info[key][i]["visib_fract"] > required_visib_fract:
                # tempPoseList.append( (point, rot, gty_info[key][i]["visib_fract"]) )   
                    gt_poses.append( {"dataset_index": dataset_index, "scene_idx": key, "point": point, "rot": rot, "visib_fract": gty_info[key][i]["visib_fract"]} )
    return gt_poses


class Dataloader(Dataset):
    def __init__(self, idx, radius, num_of_points, center_transform,
                 partition, 
                 dataset_index_list, 
                 data_path,
                 visib_fract,
                 regular_grid,
                 normals_required,
                 rlast=6):

        self.idx = idx
        self.rlast = rlast
        self.radius = radius
        self.num_of_points = num_of_points
        self.normals_required = normals_required
        self.partition = partition
        self.regular_grid = regular_grid
        
        self.data_path = data_path

        self.center_transform = np.zeros(3, dtype=np.float64) if center_transform is None else np.asarray(center_transform, dtype=np.float64)

        self.gt_poses = []

        for dataset_index in dataset_index_list:

            gt_file = self.data_path + str(dataset_index).zfill(6) + "/scene_gt.json"
            with open(gt_file) as file:
                gty = json.load(file)

            gt_file = self.data_path + str(dataset_index).zfill(6) + "/scene_gt_info.json"
            with open(gt_file) as file:
                gty_info = json.load(file)
            self.gt_poses += gtreadvis(self.idx, gty, gty_info, dataset_index, visib_fract)

        self.dataset_len = len(self.gt_poses)

        print("Instances in dataset:", self.dataset_len)

    
    def __getitem__(self, item):
        current_scene_index = self.gt_poses[item]['scene_idx']
        dataset_index = self.gt_poses[item]['dataset_index']

        
        img_path = self.data_path + str(dataset_index).zfill(6) + "/depth/" + str(current_scene_index).zfill(6) + ".png"
        if not Path(img_path).exists():
            img_path = self.data_path + str(dataset_index).zfill(6) + "/depth/" + str(current_scene_index).zfill(6) + ".tif"


        camera_path = self.data_path + str(dataset_index).zfill(6) + "/scene_camera.json"
        with open(camera_path) as file:
            camera_param = json.load(file)
        cameraMat = camera_param[str(current_scene_index)]['cam_K']
        cameraMat = np.asarray(cameraMat, dtype=np.float64).reshape(3, 3)
        depth_scale = camera_param[str(current_scene_index)]['depth_scale']

        transform = np.eye(4)
        transform[0:3, 3] = np.asarray(self.gt_poses[item]['point'], dtype=np.float64)
        transform[0:3, 0:3] = np.asarray(self.gt_poses[item]['rot'], dtype=np.float64)

        radius = self.radius

        voxel_size = 1
        # if False:
        if self.partition == "train":
            depth_image_noise = add_depth_image_noise
            # radius *= (1 + np.random.normal(0, 0.05))  # Add some noise to the radius
            radius *= (1 + np.random.normal(0, 0.15))  # Add some noise to the radius
            voxel_size = 1 + np.random.normal(0, 0.20)
        else:
            depth_image_noise = None

        center_transform_matrix = np.eye(4)
        center_transform_matrix[0:3, 3] = self.center_transform
        center_offset = transform @ center_transform_matrix
        t_est = center_offset[0:3, 3:4]

        # when training we aim for the object center as the correct translation.
        if self.partition in {"train", "val", "test"}:
            transform[0:3, 3] = center_offset[0:3, 3]

        if self.partition == "train":
            t_est = t_est + np.random.normal(0, 1.0, t_est.shape) * self.radius * 0.1  # Add noise to the translation estimate
            if not self.regular_grid:
                t_est[2] += np.random.normal(0, 1.0) * self.radius * 0.5  # Add noise to the translation estimate

        if self.regular_grid:
            data, point_array = load_data(t_est[:,0], img_path, cameraMat, depth_scale, radius, self.num_of_points, self.normals_required, depth_image_noise, voxel_size=voxel_size) # TODO: test voxel size
        else:
            data, point_array = load_data_crop(t_est[:,0], img_path, cameraMat, depth_scale, radius, self.num_of_points, self.normals_required, depth_image_noise, voxel_size=voxel_size) # TODO: test voxel size

        # t_est = transform[:3, 3:4] # .transpose(2, 1) # .cpu().numpy()

        t_grid_frame = translation_grid.get_translation_grid_frame(
            frame_radius=self.radius,
            t_frame_est=t_est, # .transpose(2, 1) # .cpu().numpy()
            random_rotation=self.partition == "train",
            regular=self.regular_grid,
        )

        inst: dict[str, np.ndarray] = dict(
            pc_norm=data.astype(np.float32),
            pc=point_array.astype(np.float32),
            t=transform[:3, 3:4].astype(np.float32),
        )
        inst["t_grid_frame"] = t_grid_frame.astype(np.float32)
        inst["t_est"] = t_est.astype(np.float32)

        rlast = self.rlast

        rot_idx = np.asarray(
            rotation_grid.get_closest_pix(transform[:3, :3], rlast),
            dtype=np.int64,
        )
        inst[f"rot_idx_target_{rlast}"] = np.expand_dims(rot_idx, axis=0)

        inst[f"transform"] = transform.astype(np.float32)

        return inst
    
    def __len__(self):
        return self.dataset_len



import pandas as pd

class GPVN_data_engine(Dataset):
    def __init__(self, num_of_points, datafolder, training_models, radius, center_transform=None, partition='train'):

        self.partition = partition
        self.train_index = 1

        # self.object_set_list = []
        self.full_dataset = []

        self.num_of_points = num_of_points

        self.object_set_set = {}

        for label, file_string in training_models:

            cad_string = file_string 
            
            obj_cad = o3d.io.read_triangle_mesh(cad_string)

            # subsample 2048 points
            obj_pc = obj_cad.sample_points_poisson_disk(2048)

            obj_pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5, max_nn=30), False)

            # o3d.visualization.draw_geometries([obj_pc],point_show_normal=True)

            model_pc = np.concatenate([np.asarray(obj_pc.points), np.asarray(obj_pc.normals)], axis=1)

            self.center_transform = center_transform

            # label = file_string # .split('/')[-1]
            # print( label )

            self.object_set_set[label] = {"obj_pc": obj_pc, "model_pc": model_pc, "radius": radius}
        
        # object_set_set_keys = list(self.object_set_set.keys())

        df = pd.read_pickle(datafolder + "good_poses.pkl")

        if partition == "train":
            df = df[200:]
            # pass
        else:
            df = df[:200]

        # import pdb; pdb.set_trace()
        for _, pe_set in df.iterrows():
            scene = datafolder + pe_set["pc"].strip("\n") + "point_cloud.pcd"
            model_info = str(pe_set["idx"])
            transform = pe_set["cam2obj"]

            # import pdb; pdb.set_trace()
            self.full_dataset.append({"cloud": scene, "label": model_info, "transform": transform})
 

    def __getitem__(self, item):

        object_set = self.object_set_set[self.full_dataset[item]["label"]]

        radius = object_set["radius"]


        cloud_name = self.full_dataset[item]["cloud"]

        modelCloud = o3d.io.read_point_cloud(cloud_name)

        # print("Loading point cloud: ", cloud_name)
        # o3d.visualization.draw_geometries([modelCloud], point_show_normal=False) 

        transform = np.asarray(self.full_dataset[item]["transform"], dtype=np.float32).copy()

        # new_center = np.matmul(model_center, gt_pose[:3,:3].transpose())
        # new_center = new_center + gt_pose[:3,3]
        # all_new_center = [new_center]


        center_transform_matrix = np.eye(4)
        center_transform_matrix[0:3, 3] = self.center_transform
        center_offset = transform @ center_transform_matrix
        # t_est = center_offset[0:3, 3:4]
        center_offset = center_offset[0:3, 3:4].flatten()


        # all_new_center = transform @ np.concatenate([model_center, np.ones((1))])
        # all_new_center = all_new_center[:3]

        # import pdb; pdb.set_trace()

        # print("Size of point cloud before filtering: ", len(modelCloud.points))

        input_pointcloud = np.concatenate([np.asarray(modelCloud.points), np.asarray(modelCloud.normals)], axis=1)
        input_pointcloud = input_pointcloud[input_pointcloud[:,2] < center_offset[2] + radius*1.5]
        input_pointcloud = input_pointcloud[input_pointcloud[:,2] > center_offset[2] - radius*1.5]
        input_pointcloud = input_pointcloud[input_pointcloud[:,1] < center_offset[1] + radius*1.5]
        input_pointcloud = input_pointcloud[input_pointcloud[:,1] > center_offset[1] - radius*1.5]
        input_pointcloud = input_pointcloud[input_pointcloud[:,0] < center_offset[0] + radius*1.5]
        input_pointcloud = input_pointcloud[input_pointcloud[:,0] > center_offset[0] - radius*1.5]

        # print("Size of point cloud after filtering: ", len(input_pointcloud))


        # centerTree = KDTree(all_new_center, leaf_size=2)
        # dist, indecies = centerTree.query(input_pointcloud[:, :3], k=1)
        # input_pointcloud = input_pointcloud[dist.flatten() < radius*1.5, :]


        centerTreeFilter = KDTree([center_offset], leaf_size=2)
        distFilter, _ = centerTreeFilter.query(input_pointcloud[:, :3], k=1)
        pointlist = input_pointcloud[distFilter.flatten() < radius, :]


        if len(pointlist) == 0:
            raise ValueError(f"No point cloud points found within radius {radius} of {center_offset}")

        pointlist = pointlist[np.random.randint(0, len(pointlist), size=self.num_of_points)]

        point_array = np.array(pointlist)[:self.num_of_points, :]

        # print("Time taken for shuffling: ", time.time() - start_time)

        # sphere_scene_pointcloud = o3d.geometry.PointCloud()
        # sphere_scene_pointcloud.points = o3d.utility.Vector3dVector(point_array[:,:3])
        # sphere_scene_pointcloud.normals = o3d.utility.Vector3dVector(point_array[:,3:])
        # o3d.visualization.draw_geometries([sphere_scene_pointcloud], point_show_normal=True) 

        data = pc_center2cp(point_array, center_offset)  # point_array[:NUM_POINT,:6]
        # data, std_data = normalize_1d(data)
        data = scale_by_radius(data, radius)



        # t_est = transform[:3, 3:4] # .transpose(2, 1) # .cpu().numpy()
        t_est = center_offset.reshape(3, 1) # .transpose(2, 1) # .cpu().numpy()

        if self.partition in {"train", "val", "test"}:
            transform[0:3, 3] = center_offset[0:3, 3]

        if self.partition == "train":
            t_est = t_est + np.random.normal(0, 1.0, t_est.shape) * radius * 0.1  # Add noise to the translation estimate


        t_grid_frame = translation_grid.get_translation_grid_frame(
            frame_radius=radius,
            t_frame_est=t_est, # .transpose(2, 1) # .cpu().numpy()
            random_rotation=True, # self.p.grid_random_rotate,
            regular=True,
        )

        inst: dict[str, np.ndarray] = dict(
            pc_norm=data.astype(np.float32),
            pc=point_array.astype(np.float32),
            t=transform[:3, 3:4].astype(np.float32),
        )
        inst["t_grid_frame"] = t_grid_frame.astype(np.float32)
        inst["t_est"] = t_est.astype(np.float32)

        rlast = 6

        rot_idx = np.asarray(
            rotation_grid.get_closest_pix(transform[:3, :3], rlast),
            dtype=np.int64,
        )
        inst[f"rot_idx_target_{rlast}"] = np.expand_dims(rot_idx, axis=0)

        inst[f"transform"] = transform.astype(np.float32)

        return inst


        # inst = dict(pc_norm=data.astype(np.float32), pc=point_array.astype(np.float32), transform=transform.astype(np.float32))

        # t_est = transform[:3, 3:4] # .transpose(2, 1) # .cpu().numpy()
        
        # inst["t_est"] = t_est.astype(np.float32)

        # return inst



    def __len__(self):
        return len(self.full_dataset)

