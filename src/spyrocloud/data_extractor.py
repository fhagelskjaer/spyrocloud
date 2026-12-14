import torch

def compute_rotation_and_neighbors(transform_test, xyz_fps_batch_tensor, x_scene, input_batch, device):    

    batch_size = transform_test.size(0)
    rotations = transform_test.size(1)
    n_keypoints = xyz_fps_batch_tensor.size(2)

    feature_vector_length = input_batch.size(1)

    xyz_fps_batch_tensor_transform = transform_test @ xyz_fps_batch_tensor.unsqueeze(0).tile((batch_size,1,1,1))

    xyz_fps_batch_tensor_transform = xyz_fps_batch_tensor_transform[:,:,:3,:]
    xyz_fps_batch_tensor_transform = xyz_fps_batch_tensor_transform.permute(0, 1, 3, 2)
    xyz_fps_batch_tensor_transform = xyz_fps_batch_tensor_transform.reshape(batch_size, -1, 3)


    neighbor_features, neighbor_distance = reduce_to_scene_neighbor_nn(xyz_fps_batch_tensor_transform, x_scene, input_batch, device)
    distance_batch = neighbor_distance.view(batch_size,3,rotations,n_keypoints)
    distance_batch = distance_batch.permute(0, 2, 1, 3)

    # neighbor_features = reduce_to_scene_neighbor(xyz_fps_batch_tensor_transform, x, input_batch, device)

    input_batch = neighbor_features.view(batch_size,feature_vector_length,rotations,n_keypoints)
    input_batch = input_batch.permute(0, 2, 1, 3)

    return input_batch, distance_batch


def reduce_to_scene_neighbor_nn(xyz_fps_test_batch, x_scene, input_batch, device):
    x_keypoint = xyz_fps_test_batch.permute(0, 2, 1)

    scene_fpi = torch.argmin(torch.cdist(x_keypoint[:,:3,:].transpose(2, 1), x_scene[:,:3,:].transpose(2, 1), p=2, compute_mode='use_mm_for_euclid_dist'), dim=2)

    batch_size, num_dims, num_points = input_batch.size()
    new_num_points = scene_fpi.size(1)
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1)*num_points
    scene_fpi = scene_fpi + idx_base
    scene_fpi = scene_fpi.view(-1)

    output_batch = input_batch.transpose(2, 1).contiguous()
    output_batch = output_batch.view(batch_size*num_points, -1)[scene_fpi, :]
    output_batch = output_batch.view(batch_size, new_num_points, num_dims)
    output_batch = output_batch.permute(0, 2, 1)

    batch_size, num_dims, num_points = x_scene.size()
    output_scene = x_scene.transpose(2, 1).contiguous()
    output_scene = output_scene.view(batch_size*num_points, -1)[scene_fpi, :]
    output_scene = output_scene.view(batch_size, new_num_points, num_dims)
    output_scene = output_scene.permute(0, 2, 1) 

    fpi_distance = x_keypoint[:,:3,:] - output_scene[:,:3,:]

    return output_batch, fpi_distance


def reduce_to_scene_neighbor_compare(xyz_fps_test_batch, x_scene, input_batch, device):
        x_keypoint = xyz_fps_test_batch.permute(0, 2, 1)
        distance_matrix = torch.cdist(x_keypoint[:,:3,:].transpose(2, 1), x_scene[:,:3,:].transpose(2, 1))
        dist_recip = 1.0 / (distance_matrix + 1e-8)
        norm = torch.sum(dist_recip, dim=2, keepdim=True)
        weight = dist_recip / norm
        interpolated_feats = torch.bmm(weight, input_batch.permute(0, 2, 1))
        output_batch = interpolated_feats.transpose(1, 2)

        scene_fpi = torch.argmin(distance_matrix, dim=2)
        batch_size, num_dims, num_points = input_batch.size()
        new_num_points = scene_fpi.size(1)
        idx_base = torch.arange(0, batch_size, device=device).view(-1, 1)*num_points
        scene_fpi = scene_fpi + idx_base
        scene_fpi = scene_fpi.view(-1)

        batch_size, num_dims, num_points = x_scene.size()
        output_scene = x_scene.transpose(2, 1).contiguous()
        output_scene = output_scene.view(batch_size*num_points, -1)[scene_fpi, :]
        output_scene = output_scene.view(batch_size, new_num_points, num_dims)
        output_scene = output_scene.permute(0, 2, 1) 

        fpi_distance = x_keypoint[:,:3,:] - output_scene[:,:3,:]
        return output_batch, fpi_distance


def reduce_to_scene_neighbor(xyz_fps_test_batch, x_scene, input_batch, device):
        x_keypoint = xyz_fps_test_batch.permute(0, 2, 1)
        distance_matrix = torch.cdist(x_keypoint[:,:3,:].transpose(2, 1), x_scene[:,:3,:].transpose(2, 1))
        dist_recip = 1.0 / (distance_matrix + 1e-8)
        norm = torch.sum(dist_recip, dim=2, keepdim=True)
        weight = dist_recip / norm
        interpolated_feats = torch.bmm(weight, input_batch.permute(0, 2, 1))
        output_batch = interpolated_feats.transpose(1, 2)
        return output_batch
