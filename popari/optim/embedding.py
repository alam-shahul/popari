import numpy as np
import torch
from tqdm.auto import trange

from popari.optim.batching import build_spatial_embedding_batches
from popari.optim.nesterov import NesterovGD
from popari.optim.projection import project2simplex, project2simplex_


def _embedding_loss(
    embedding,
    quadratic_factor,
    linear_factor,
    constant,
    prior_x_mode,
    prior_x,
    *,
    neighbor_embeddings=None,
    spatial_affinity=None,
):
    """Return the conditional embedding objective as a scalar tensor."""

    loss = ((embedding @ quadratic_factor) * embedding).sum() / 2
    loss -= (embedding * linear_factor).sum()
    loss += constant / 2

    magnitude = torch.linalg.norm(embedding, dim=1, ord=1, keepdim=True)
    if prior_x_mode == "exponential shared fixed":
        loss += prior_x[0][0] * magnitude.sum()
    elif prior_x_mode is not None:
        raise NotImplementedError(f"Unsupported embedding prior: {prior_x_mode!r}")

    if neighbor_embeddings is not None:
        if spatial_affinity is None:
            raise ValueError("spatial_affinity is required with neighbor_embeddings.")
        normalized = embedding / magnitude
        loss += (neighbor_embeddings @ spatial_affinity).mul(normalized).sum() / 2

    return loss


@torch.no_grad()
def estimate_weight_wonbr(
    level,
    Y,
    M,
    X,
    sigma_yx,
    prior_x_mode,
    prior_x,
    n_epochs=1000,
    tol=1e-6,
    update_alg="gd",
):
    """Estimate weights without spatial information - equivalent to vanilla NMF.

    Optimizes the follwing objective with respect to hidden state X:

    min 1/2σ^2 || Y - X MT ||_2^2 + lam || X ||_1
    grad = X MT M / σ^2 - Y MT / σ^2 + lam

    TODO: use (projected) Nesterov GD. not urgent

    Args:
        Y (torch.Tensor):
    """

    # Precomputing quantities
    MTM = M.T @ M / (sigma_yx**2)
    YM = Y @ M / (sigma_yx**2)
    Ynorm = torch.square(Y).sum() / (sigma_yx**2)
    step_size = 1 / torch.linalg.eigvalsh(MTM).max().item()
    loss_prev, loss = np.inf, np.nan

    def gradient_update(X):
        """TODO:UNTESTED."""
        quadratic_term_gradient = X @ MTM
        linear_term_gradient = YM
        if prior_x_mode == "exponential shared fixed":
            linear_term_gradient = linear_term_gradient - prior_x[0][None]
        elif not prior_x_mode:
            pass
        else:
            raise NotImplementedError
        loss = _embedding_loss(X, MTM, YM, Ynorm, prior_x_mode, prior_x).item()
        gradient = quadratic_term_gradient - linear_term_gradient
        X = X.sub(gradient, alpha=step_size)
        X = torch.clip(X, min=1e-10)

        return X, loss

    progress_bar = trange(
        n_epochs,
        desc="Embedding optimization",
        leave=False,
        disable=level.verbose < 2,
        dynamic_ncols=True,
        mininterval=1,
    )
    for epoch in progress_bar:
        X_prev = X.clone()
        if update_alg == "mu":
            # TODO: it seems like loss might not always decrease...
            X.clip_(min=1e-10)
            loss = _embedding_loss(X, MTM, YM, Ynorm, prior_x_mode, prior_x)
            numerator = YM
            denominator = X @ MTM
            if prior_x_mode == "exponential shared fixed":
                # see sklearn.decomposition.NMF
                denominator.add_(prior_x[0][None])
            elif not prior_x_mode:
                pass
            else:
                raise NotImplementedError

            loss = loss.item()
            assert loss <= loss_prev * (1 + 1e-4), (loss_prev, loss, (loss_prev - loss) / loss)
            multiplicative_factor = numerator / denominator
            X.mul_(multiplicative_factor).clip_(min=1e-10)

            # X, loss = multiplicative_update(X_prev)
        elif update_alg == "gd":
            X, loss = gradient_update(X)
        else:
            raise NotImplementedError

        dX = torch.abs((X_prev - X) / torch.linalg.norm(X, dim=1, ord=1, keepdim=True)).max().item()
        do_stop = dX < tol
        progress_bar.set_description(
            f"Updating weight w/o nbrs: loss = {loss:.1e} "
            f"%δloss = {(loss_prev - loss) / loss:.1e} "
            f"%δX = {dX:.1e}",
        )
        loss_prev = loss
        if do_stop:
            break
    progress_bar.close()
    return loss, X


@torch.no_grad()
def estimate_weights_nonspatial(
    level,
    M,
    X=None,
    *,
    n_epochs=None,
    tol=1e-6,
    check_frequency=10,
):
    """Estimate all sample embeddings in one projected-gradient loop."""

    if n_epochs is None:
        n_epochs = level.embedding_mini_iterations
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive.")
    if check_frequency <= 0:
        raise ValueError("check_frequency must be positive.")

    X = level.embeddings.clone() if X is None else X.clone()
    M = M.to(level.context["device"])
    gram = M.T @ M
    step_size = 1 / torch.linalg.eigvalsh(gram).max().item()
    linear = torch.empty_like(X)
    prior_gradient = torch.zeros_like(X)
    sample_codes = torch.empty(X.shape[0], dtype=torch.long, device=X.device)

    for sample_index, sample in enumerate(level.sample_names):
        indices = level.sample_indices[sample]
        expression = level.Ys[sample_index].to(level.context["device"])
        linear.index_copy_(0, indices, expression @ M)
        sample_codes.index_fill_(0, indices, sample_index)
        prior_mode = level.prior_x_modes[sample_index]
        if prior_mode == "exponential shared fixed":
            prior = level.prior_xs[sample_index][0].to(X.device)
            penalty = level.sigma_yxs[sample_index].square() * prior
            prior_gradient.index_copy_(0, indices, penalty.expand(len(indices), -1))
        elif prior_mode is not None:
            raise NotImplementedError(f"Unsupported embedding prior: {prior_mode!r}")

    active_samples = torch.ones(len(level.sample_names), dtype=torch.bool, device=X.device)
    progress_bar = trange(
        n_epochs,
        desc="Batched embedding optimization",
        leave=False,
        disable=level.verbose < 2,
        dynamic_ncols=True,
        mininterval=1,
    )
    for epoch in progress_bar:
        previous = X
        updated = torch.clamp(X - step_size * (X @ gram - linear + prior_gradient), min=1e-10)
        active_cells = active_samples[sample_codes]
        X = torch.where(active_cells[:, None], updated, X)

        if (epoch + 1) % check_frequency == 0 or epoch + 1 == n_epochs:
            relative_change = torch.abs((X - previous) / torch.linalg.norm(X, dim=1, ord=1, keepdim=True)).amax(1)
            sample_change = torch.zeros(len(level.sample_names), dtype=X.dtype, device=X.device)
            sample_change.scatter_reduce_(0, sample_codes, relative_change, reduce="amax", include_self=False)
            active_samples &= sample_change >= tol
            progress_bar.set_postfix(delta=f"{sample_change.max().item():.1e}")
            if not active_samples.any().item():
                break
    progress_bar.close()

    losses = []
    for sample_index, sample in enumerate(level.sample_names):
        indices = level.sample_indices[sample]
        sigma_squared = level.sigma_yxs[sample_index].square()
        expression = level.Ys[sample_index].to(level.context["device"])
        losses.append(
            _embedding_loss(
                X[indices],
                gram / sigma_squared,
                linear[indices] / sigma_squared,
                expression.square().sum() / sigma_squared,
                level.prior_x_modes[sample_index],
                tuple(value.to(X.device) for value in level.prior_xs[sample_index]),
            ),
        )
    return torch.stack(losses).mean().item(), X


@torch.no_grad()
def estimate_weights_spatial(
    level,
    M,
    X=None,
    *,
    batches=None,
    n_epochs=None,
    tol=1e-5,
    check_frequency=1,
    inner_iterations=100,
    rng=None,
):
    """Estimate all spatially coupled embeddings in one batched loop."""

    if n_epochs is None:
        n_epochs = level.embedding_mini_iterations
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive.")
    if check_frequency <= 0:
        raise ValueError("check_frequency must be positive.")
    if inner_iterations <= 0:
        raise ValueError("inner_iterations must be positive.")
    X = level.embeddings.clone() if X is None else X.clone()
    M = M.to(level.context["device"])
    gram = M.T @ M
    largest_eigenvalue = torch.linalg.eigvalsh(gram).max().item()
    num_samples = len(level.sample_names)
    num_observations = len(X)

    linear = torch.empty_like(X)
    inverse_variance = X.new_empty((num_observations, 1))
    prior_rate = X.new_zeros((num_observations, 1))
    sample_codes = torch.empty(num_observations, dtype=torch.long, device=X.device)
    expression_norms = []
    for sample_index, sample in enumerate(level.sample_names):
        indices = level.sample_indices[sample]
        expression = level.Ys[sample_index].to(level.context["device"])
        sample_inverse_variance = level.sigma_yxs[sample_index].square().reciprocal()
        linear.index_copy_(0, indices, (expression @ M) * sample_inverse_variance)
        inverse_variance.index_copy_(0, indices, sample_inverse_variance.expand(len(indices), 1))
        sample_codes.index_fill_(0, indices, sample_index)
        expression_norms.append(expression.square().sum() * sample_inverse_variance)
        prior_mode = level.prior_x_modes[sample_index]
        if prior_mode == "exponential shared fixed":
            sample_prior = level.prior_xs[sample_index][0][0].to(X.device)
            prior_rate.index_copy_(0, indices, sample_prior.expand(len(indices), 1))
        elif prior_mode is not None:
            raise NotImplementedError(f"Unsupported embedding prior: {prior_mode!r}")

    affinities = torch.stack([level.spatial_affinity.for_sample(sample) for sample in level.sample_names])
    base_step_size = level.embedding_step_size_multiplier / (largest_eigenvalue * inverse_variance)
    magnitude = torch.linalg.norm(X, dim=1, ord=1, keepdim=True)
    normalized = X / magnitude

    def update_magnitude(indices=None):
        if indices is None:
            selected_normalized = normalized
            selected_linear = linear
            selected_inverse_variance = inverse_variance
            selected_prior = prior_rate
        else:
            selected_normalized = normalized.index_select(0, indices)
            selected_linear = linear.index_select(0, indices)
            selected_inverse_variance = inverse_variance.index_select(0, indices)
            selected_prior = prior_rate.index_select(0, indices)
        numerator = (selected_linear * selected_normalized).sum(dim=1, keepdim=True)
        numerator.sub_(selected_prior / 2)
        denominator = ((selected_normalized @ gram) * selected_normalized).sum(dim=1, keepdim=True)
        denominator.mul_(selected_inverse_variance)
        updated = numerator.div_(denominator).clamp_(min=1e-5)
        if indices is None:
            magnitude.copy_(updated)
        else:
            magnitude.index_copy_(0, indices, updated)

    active_samples = torch.ones(num_samples, dtype=torch.bool, device=X.device)
    progress_bar = trange(
        n_epochs,
        desc="Batched spatial embedding optimization",
        leave=False,
        disable=level.verbose < 2,
        dynamic_ncols=True,
        mininterval=1,
    )
    for epoch in progress_bar:
        epoch_batches = build_spatial_embedding_batches(level, rng=rng) if batches is None else batches
        update_magnitude()
        previous_normalized = normalized.clone()

        for batch in epoch_batches:
            active_rows = active_samples.index_select(0, batch.sample_ids)
            indices = batch.indices[active_rows]
            batch_sample_ids = batch.sample_ids[active_rows]
            positions = batch.positions[active_rows]
            if len(indices) == 0:
                continue

            neighbor_normalized = torch.index_select(level.adjacency_matrix, 0, indices) @ normalized
            packed_neighbors = normalized.new_zeros((num_samples, batch.max_sample_size, level.K))
            packed_neighbors[batch_sample_ids, positions] = neighbor_normalized
            packed_spatial = torch.bmm(packed_neighbors, affinities)
            spatial_linear = -packed_spatial[batch_sample_ids, positions]

            normalized_batch = normalized.index_select(0, indices).contiguous()
            magnitude_batch = magnitude.index_select(0, indices).contiguous()
            optimizer = NesterovGD(
                normalized_batch,
                base_step_size.index_select(0, indices) / magnitude_batch.square(),
            )
            present_samples = torch.zeros(num_samples, dtype=torch.bool, device=X.device)
            present_samples[batch_sample_ids] = True
            active_batch_samples = present_samples.clone()

            for inner_iteration in range(inner_iterations):
                if level.embedding_acceleration_trick:
                    update_magnitude(indices)
                magnitude_batch = magnitude.index_select(0, indices)
                normalized_batch = normalized.index_select(0, indices)
                expression_gradient = (normalized_batch @ gram).mul_(
                    inverse_variance.index_select(0, indices) * magnitude_batch.square(),
                )
                batch_linear = linear.index_select(0, indices) * magnitude_batch + spatial_linear
                gradient = expression_gradient - batch_linear
                gradient.sub_(gradient.sum(dim=1, keepdim=True))

                previous_batch = normalized_batch
                candidate = optimizer.step(gradient)
                if level.use_inplace_ops:
                    candidate = project2simplex_(candidate, dim=1)
                else:
                    candidate = project2simplex(candidate, dim=1)
                active_batch_rows = active_batch_samples.index_select(0, batch_sample_ids)
                normalized_batch = torch.where(active_batch_rows[:, None], candidate, normalized_batch)
                optimizer.set_parameters(normalized_batch)
                normalized.index_copy_(0, indices, normalized_batch)

                should_check = (inner_iteration + 1) % check_frequency == 0 or inner_iteration + 1 == inner_iterations
                if should_check:
                    row_change = (normalized_batch - previous_batch).abs().amax(dim=1)
                    sample_change = normalized.new_zeros(num_samples)
                    sample_change.scatter_reduce_(
                        0,
                        batch_sample_ids,
                        row_change,
                        reduce="amax",
                        include_self=False,
                    )
                    active_batch_samples &= ~present_samples | (sample_change >= tol)
                    if not (active_batch_samples & present_samples).any().item():
                        break

        should_check = (epoch + 1) % check_frequency == 0 or epoch + 1 == n_epochs
        if should_check:
            row_change = (normalized - previous_normalized).abs().amax(dim=1)
            sample_change = normalized.new_zeros(num_samples)
            sample_change.scatter_reduce_(0, sample_codes, row_change, reduce="amax", include_self=False)
            active_samples &= sample_change >= tol
            progress_bar.set_postfix(delta=f"{sample_change.max().item():.1e}")
            if not active_samples.any().item():
                break
    progress_bar.close()

    final_embeddings = normalized * magnitude
    neighbor_normalized = level.adjacency_matrix @ normalized
    losses = []
    for sample_index, sample in enumerate(level.sample_names):
        indices = level.sample_indices[sample]
        losses.append(
            _embedding_loss(
                final_embeddings.index_select(0, indices),
                gram * inverse_variance[indices[0]],
                linear.index_select(0, indices),
                expression_norms[sample_index],
                level.prior_x_modes[sample_index],
                tuple(value.to(X.device) for value in level.prior_xs[sample_index]),
                neighbor_embeddings=neighbor_normalized.index_select(0, indices),
                spatial_affinity=affinities[sample_index],
            ),
        )
    return torch.stack(losses).mean().item(), final_embeddings
