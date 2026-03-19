from __future__ import annotations

from typing import Sequence, Tuple

import torch


def _empty_voxel_output(
    points: torch.Tensor,
    max_points: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    channels = int(points.shape[1]) if points.dim() == 2 else 0
    voxels = points.new_zeros((0, max_points, channels))
    coors = torch.zeros((0, 3), dtype=torch.int, device=points.device)
    num_points = torch.zeros((0,), dtype=torch.int, device=points.device)
    return voxels, coors, num_points


def differentiable_hard_voxelize(
    points: torch.Tensor,
    voxel_size: Sequence[float],
    coors_range: Sequence[float],
    max_points: int,
    max_voxels: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hard voxelization implemented with PyTorch ops to keep point gradients.

    Point-to-voxel assignment remains discrete. Once assignments are fixed,
    writing point features into voxel slots stays differentiable with respect to
    the point features, which is sufficient for attack-time gradient flow.
    """
    if points.dim() != 2:
        raise ValueError(f"points must be [N, C], got shape={tuple(points.shape)}")
    if points.shape[1] < 3:
        raise ValueError("points must have at least xyz channels")
    if max_points <= 0:
        raise ValueError(f"max_points must be > 0, got {max_points}")
    if max_voxels <= 0:
        return _empty_voxel_output(points, max_points)
    if points.shape[0] == 0:
        return _empty_voxel_output(points, max_points)

    with torch.no_grad():
        voxel_size_t = points.new_tensor(voxel_size, dtype=torch.float32)
        coors_range_t = points.new_tensor(coors_range, dtype=torch.float32)
        grid_size = torch.floor((coors_range_t[3:] - coors_range_t[:3]) / voxel_size_t).to(
            dtype=torch.long
        )

        coors_xyz = torch.floor((points.detach()[:, :3] - coors_range_t[:3]) / voxel_size_t).to(
            dtype=torch.long
        )
        valid_mask = ((coors_xyz >= 0) & (coors_xyz < grid_size)).all(dim=1)

    if not bool(valid_mask.any()):
        return _empty_voxel_output(points, max_points)

    points_valid = points[valid_mask]
    # Match the vendor hard voxelizer coordinate order: (z, y, x).
    coors_valid = coors_xyz[valid_mask][:, [2, 1, 0]]

    grid_y = int(grid_size[1].item())
    grid_x = int(grid_size[0].item())
    flat_keys = coors_valid[:, 0] * (grid_y * grid_x) + coors_valid[:, 1] * grid_x + coors_valid[:, 2]

    point_order = torch.arange(flat_keys.shape[0], device=points.device, dtype=torch.long)
    stable_sort_keys = flat_keys * (flat_keys.shape[0] + 1) + point_order
    sorted_idx = torch.argsort(stable_sort_keys)
    sorted_keys = flat_keys[sorted_idx]

    is_first = torch.ones_like(sorted_keys, dtype=torch.bool)
    if sorted_keys.numel() > 1:
        is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]

    group_idx_sorted = torch.cumsum(is_first.to(dtype=torch.long), dim=0) - 1
    num_groups = int(group_idx_sorted[-1].item()) + 1

    first_point_idx_by_key_order = sorted_idx[is_first]
    key_order_to_first_occ_order = torch.argsort(first_point_idx_by_key_order)

    key_group_to_occ_group = torch.empty(num_groups, dtype=torch.long, device=points.device)
    key_group_to_occ_group[key_order_to_first_occ_order] = torch.arange(
        num_groups,
        device=points.device,
        dtype=torch.long,
    )

    voxel_ids = torch.empty_like(group_idx_sorted)
    voxel_ids[sorted_idx] = key_group_to_occ_group[group_idx_sorted]

    num_voxels = min(num_groups, int(max_voxels))
    if num_voxels <= 0:
        return _empty_voxel_output(points, max_points)

    voxel_mask = voxel_ids < num_voxels
    if not bool(voxel_mask.any()):
        return _empty_voxel_output(points, max_points)

    points_kept = points_valid[voxel_mask]
    voxel_ids_kept = voxel_ids[voxel_mask]

    kept_order = torch.arange(voxel_ids.shape[0], device=points.device, dtype=torch.long)[voxel_mask]
    sort_keys_kept = voxel_ids_kept * (voxel_ids.shape[0] + 1) + kept_order
    kept_sorted_idx = torch.argsort(sort_keys_kept)

    voxel_ids_sorted = voxel_ids_kept[kept_sorted_idx]
    points_sorted = points_kept[kept_sorted_idx]

    slot_pos = torch.arange(voxel_ids_sorted.numel(), device=points.device, dtype=torch.long)
    voxel_start = torch.ones_like(voxel_ids_sorted, dtype=torch.bool)
    if voxel_ids_sorted.numel() > 1:
        voxel_start[1:] = voxel_ids_sorted[1:] != voxel_ids_sorted[:-1]

    start_indices = torch.zeros_like(slot_pos)
    start_indices[voxel_start] = slot_pos[voxel_start]
    start_indices = torch.cummax(start_indices, dim=0).values
    slot_ids = slot_pos - start_indices

    within_limit = slot_ids < max_points
    voxel_ids_final = voxel_ids_sorted[within_limit]
    slot_ids_final = slot_ids[within_limit]
    points_final = points_sorted[within_limit]

    voxels = points.new_zeros((num_voxels, max_points, points.shape[1]))
    if voxel_ids_final.numel() > 0:
        voxels[voxel_ids_final, slot_ids_final] = points_final

    num_points_per_voxel = torch.bincount(voxel_ids_final, minlength=num_voxels).to(
        dtype=torch.int,
        device=points.device,
    )

    first_occ_valid_indices = first_point_idx_by_key_order[key_order_to_first_occ_order][:num_voxels]
    coors_out = coors_valid[first_occ_valid_indices].to(dtype=torch.int)

    return voxels.contiguous(), coors_out.contiguous(), num_points_per_voxel.contiguous()


__all__ = ["differentiable_hard_voxelize"]
