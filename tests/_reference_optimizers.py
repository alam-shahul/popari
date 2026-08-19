import torch

from popari.optim.nesterov import NesterovGD
from popari.optim.projection import project2simplex, project2simplex_


@torch.no_grad()
def sequential_spatial_embedding_reference(level, batches, *, inner_iterations=100, tol=1e-5):
    """Run the historical sample-sequential update with injected batches."""

    metagenes = level.metagenes.to(level.context["device"])
    global_normalized = level.embeddings / level.embeddings.sum(dim=1, keepdim=True)
    updated_embeddings = level.embeddings.clone()

    for sample_index, sample in enumerate(level.sample_names):
        sample_indices = level.sample_indices[sample]
        local_by_global = torch.full(
            (level.adata.n_obs,),
            -1,
            dtype=torch.long,
            device=sample_indices.device,
        )
        local_by_global[sample_indices] = torch.arange(len(sample_indices), device=sample_indices.device)
        expression = level.Ys[sample_index].to(level.context["device"])
        sigma_yx = level.sigma_yxs[sample_index]
        quadratic = metagenes.T @ metagenes / sigma_yx.square()
        linear = expression @ metagenes / sigma_yx.square()
        base_step_size = level.embedding_step_size_multiplier / torch.linalg.eigvalsh(quadratic).max().item()
        embedding = updated_embeddings.index_select(0, sample_indices)
        magnitude = embedding.sum(dim=1, keepdim=True)
        normalized = embedding / magnitude
        global_normalized = global_normalized.clone()
        global_normalized.index_copy_(0, sample_indices, normalized)
        affinity = level.spatial_affinity.for_sample(sample).to(level.context["device"])

        def update_magnitude():
            magnitude.copy_((linear * normalized).sum(dim=1, keepdim=True))
            prior_mode = level.prior_x_modes[sample_index]
            if prior_mode == "exponential shared fixed":
                magnitude.sub_(level.prior_xs[sample_index][0][0] / 2)
            elif prior_mode is not None:
                raise NotImplementedError
            denominator = ((normalized @ quadratic) * normalized).sum(dim=1, keepdim=True)
            magnitude.div_(denominator).clamp_(min=1e-5)

        update_magnitude()
        for batch in batches:
            sample_rows = batch.sample_ids == sample_index
            if not sample_rows.any():
                continue
            global_indices = batch.indices[sample_rows]
            local_indices = local_by_global.index_select(0, global_indices)
            spatial_linear = -(
                torch.index_select(level.adjacency_matrix, 0, global_indices) @ global_normalized @ affinity
            )
            normalized_batch = normalized.index_select(0, local_indices).contiguous()
            magnitude_batch = magnitude.index_select(0, local_indices).contiguous()
            optimizer = NesterovGD(normalized_batch, base_step_size / magnitude_batch.square())

            for _ in range(inner_iterations):
                if level.embedding_acceleration_trick:
                    update_magnitude()
                magnitude_batch = magnitude.index_select(0, local_indices)
                gradient = (normalized_batch @ quadratic).mul_(magnitude_batch.square())
                gradient.sub_(linear.index_select(0, local_indices) * magnitude_batch + spatial_linear)
                gradient.sub_(gradient.sum(dim=1, keepdim=True))
                previous = normalized_batch.clone()
                normalized_batch = optimizer.step(gradient)
                normalized_batch = (
                    project2simplex_(normalized_batch, dim=1)
                    if level.use_inplace_ops
                    else project2simplex(normalized_batch, dim=1)
                )
                optimizer.set_parameters(normalized_batch)
                normalized.index_copy_(0, local_indices, normalized_batch)
                global_normalized.index_copy_(0, global_indices, normalized_batch)
                if (previous - normalized_batch).abs().max().item() < tol:
                    break

        updated_embeddings.index_copy_(0, sample_indices, normalized * magnitude)

    return updated_embeddings
