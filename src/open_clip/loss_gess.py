"""LACONIC HRG, CRS, and Gromov-Wasserstein losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import ot
import torch
import torch.distributed as dist
import torch.distributed.nn
import torch.nn.functional as F
from torch import nn

try:
    import horovod.torch as hvd
except ImportError:  # pragma: no cover - optional backend
    hvd = None


@dataclass(frozen=True)
class CRSInfo:
    """Diagnostics returned by :func:`canonical_relational_similarity`."""

    directed_affinity: torch.Tensor
    symmetric_affinity: torch.Tensor
    normalized_operator: torch.Tensor
    eigenvalues: torch.Tensor
    retained_rank: int


def _distributed_ready(world_size: int) -> bool:
    return world_size > 1 and dist.is_available() and dist.is_initialized()


def _all_gather_tensor(
    tensor: torch.Tensor,
    *,
    gather_with_grad: bool,
    local_loss: bool,
    rank: int,
    world_size: int,
    use_horovod: bool,
) -> torch.Tensor:
    """Gather equal-sized rank tensors, with a zero-communication local path."""

    if world_size <= 1:
        return tensor

    if use_horovod:
        if hvd is None:
            raise RuntimeError("Horovod was requested but is not installed.")
        if gather_with_grad:
            return hvd.allgather(tensor)
        with torch.no_grad():
            gathered = hvd.allgather(tensor)
        if local_loss:
            return gathered
        chunks = list(gathered.chunk(world_size, dim=0))
        chunks[rank] = tensor
        return torch.cat(chunks, dim=0)

    if not _distributed_ready(world_size):
        raise RuntimeError(
            "world_size is greater than one, but torch.distributed is not initialized."
        )

    if gather_with_grad:
        return torch.cat(torch.distributed.nn.all_gather(tensor), dim=0)

    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    with torch.no_grad():
        dist.all_gather(gathered, tensor)
    if not local_loss:
        gathered[rank] = tensor
    return torch.cat(gathered, dim=0)


def gather_features(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    local_loss: bool = False,
    gather_with_grad: bool = False,
    rank: int = 0,
    world_size: int = 1,
    use_horovod: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather image and text features across ranks."""

    kwargs = dict(
        gather_with_grad=gather_with_grad,
        local_loss=local_loss,
        rank=rank,
        world_size=world_size,
        use_horovod=use_horovod,
    )
    return _all_gather_tensor(image_features, **kwargs), _all_gather_tensor(
        text_features, **kwargs
    )


def gather_assist_features(
    assist_features: torch.Tensor,
    local_loss: bool = False,
    gather_with_grad: bool = False,
    rank: int = 0,
    world_size: int = 1,
    use_horovod: bool = False,
) -> torch.Tensor:
    """Gather frozen retrieval features across ranks."""

    return _all_gather_tensor(
        assist_features,
        gather_with_grad=gather_with_grad,
        local_loss=local_loss,
        rank=rank,
        world_size=world_size,
        use_horovod=use_horovod,
    )


def build_directed_hrg(similarity: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Build the directed, self-excluding high-affinity relations graph."""

    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError("similarity must be a square matrix")
    n = similarity.shape[0]
    if n < 2:
        raise ValueError("HRG construction requires at least two samples")
    if k < 1:
        raise ValueError("k must be positive")
    k = min(k, n - 1)

    diagonal_mask = torch.eye(n, dtype=torch.bool, device=similarity.device)
    candidates = similarity.masked_fill(diagonal_mask, -torch.inf)
    _, indices = torch.topk(candidates, k=k, dim=1, largest=True, sorted=False)
    weights = similarity.gather(1, indices)
    directed = torch.zeros_like(similarity)
    directed.scatter_(1, indices, weights)
    return directed


def canonical_relational_similarity(
    similarity: torch.Tensor,
    *,
    k: int = 5,
    tau: float = 0.8,
    eps: float = 1e-12,
    return_info: bool = False,
):
    """Compute CRS from cached visual cosine similarities."""

    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must lie in (0, 1]")

    original_dtype = similarity.dtype
    work = similarity.detach()
    directed = build_directed_hrg(work, k=k)
    affinity = 0.5 * (directed + directed.transpose(0, 1))

    degree = affinity.sum(dim=1, dtype=torch.float32)
    if torch.any(degree <= 0):
        raise ValueError(
            "HRG contains a non-positive degree; increase the batch size or inspect retrieval features."
        )
    d_inv_sqrt = degree.rsqrt()
    # CUDA eigh requires float32. clone() keeps in-place normalization from
    # changing the affinity returned through CRSInfo.
    normalized = affinity.to(torch.float32).clone()
    normalized.mul_(d_inv_sqrt[:, None])
    normalized.mul_(d_inv_sqrt[None, :])

    eigenvalues, eigenvectors = torch.linalg.eigh(normalized)
    eigenvalues = eigenvalues.flip(0)
    eigenvectors = eigenvectors.flip(1)

    absolute_mass = eigenvalues.abs()
    total_mass = absolute_mass.sum()
    if not torch.isfinite(total_mass) or total_mass <= eps:
        raise ValueError("normalized HRG has no finite spectral mass")
    cumulative = torch.cumsum(absolute_mass, dim=0) / total_mass
    retained_rank = int(torch.searchsorted(cumulative, cumulative.new_tensor(tau)).item()) + 1
    retained_rank = min(retained_rank, similarity.shape[0])

    retained = eigenvectors[:, :retained_rank]
    projector = retained @ retained.transpose(0, 1)
    row_scale = projector.diagonal().clamp_min(eps).rsqrt()
    crs = row_scale[:, None] * projector * row_scale[None, :]
    crs = crs.to(original_dtype).detach()

    if not return_info:
        return crs
    return crs, CRSInfo(
        directed_affinity=directed,
        symmetric_affinity=affinity,
        normalized_operator=normalized,
        eigenvalues=eigenvalues,
        retained_rank=retained_rank,
    )


def crs_from_features(
    retrieval_features: torch.Tensor,
    *,
    k: int = 5,
    tau: float = 0.8,
) -> torch.Tensor:
    """Build CRS from cached frozen retrieval embeddings."""

    with torch.no_grad():
        features = F.normalize(retrieval_features, dim=-1)
        similarity = features @ features.transpose(0, 1)
        return canonical_relational_similarity(similarity, k=k, tau=tau)


def _uniform_marginal(size: int, reference: torch.Tensor) -> torch.Tensor:
    return torch.full((size,), 1.0 / size, dtype=reference.dtype, device=reference.device)


def pot_entropic_gromov_wasserstein(
    relation: torch.Tensor,
    target: torch.Tensor,
    *,
    epsilon: float = 0.05,
    iterations: int = 5,
) -> torch.Tensor:
    """Compute entropic GW with POT's BAPG solver.

    The transport plan is detached before evaluating the factorized N x N
    objective.
    """

    if relation.ndim != 2 or relation.shape[0] != relation.shape[1]:
        raise ValueError("relation must be square")
    if target.shape != relation.shape:
        raise ValueError("target must have the same shape as relation")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if iterations < 1:
        raise ValueError("iterations must be positive")

    target = target.detach().to(device=relation.device, dtype=relation.dtype)
    n = relation.shape[0]
    p = _uniform_marginal(n, relation)
    q = _uniform_marginal(n, target)

    with torch.no_grad():
        plan = ot.gromov.BAPG_gromov_wasserstein(
            relation.detach(),
            target,
            p=p,
            q=q,
            loss_fun="square_loss",
            epsilon=epsilon,
            symmetric=True,
            max_iter=iterations,
            tol=-1.0,
            marginal_loss=True,
        )
        plan = plan.to(device=relation.device, dtype=relation.dtype)

    relation_mass = p[:, None] * p[None, :]
    target_mass = q[:, None] * q[None, :]
    source_term = (relation.square() * relation_mass).sum()
    target_term = (target.square() * target_mass).sum()
    projected_target = plan @ target @ plan.transpose(0, 1)
    cross_term = (relation * projected_target).sum()
    distortion = source_term + target_term - 2.0 * cross_term

    # With a detached plan, entropy changes the value but not the gradient.
    tiny = torch.finfo(plan.dtype).tiny
    entropy = -(plan.clamp_min(tiny) * plan.clamp_min(tiny).log()).sum()
    return distortion - epsilon * entropy.detach()


# Legacy names used by existing checkpoints and scripts.
get_similarity_spectral_target = canonical_relational_similarity
similarity_gw_loss = pot_entropic_gromov_wasserstein


class LaconicLoss(nn.Module):
    """CLIP loss plus image/text relational alignment to a shared CRS."""

    def __init__(
        self,
        local_loss: bool = False,
        gather_with_grad: bool = False,
        cache_labels: bool = True,
        rank: int = 0,
        world_size: int = 1,
        use_horovod: bool = False,
        hrg_k: int = 5,
        spectral_tau: float = 0.8,
        laconic_weight: float = 1.0,
        gw_epsilon: float = 0.05,
        gw_iterations: int = 5,
        **_: object,
    ) -> None:
        super().__init__()
        if local_loss:
            raise ValueError("LACONIC requires the complete global batch; local_loss is unsupported.")
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod
        self.hrg_k = hrg_k
        self.spectral_tau = spectral_tau
        self.laconic_weight = laconic_weight
        self.gw_epsilon = gw_epsilon
        self.gw_iterations = gw_iterations
        self._label_cache = {}

    def _labels(self, device: torch.device, size: int) -> torch.Tensor:
        key = (device, size)
        if not self.cache_labels or key not in self._label_cache:
            labels = torch.arange(size, device=device, dtype=torch.long)
            if self.cache_labels:
                self._label_cache[key] = labels
            return labels
        return self._label_cache[key]

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
        assist_features: Optional[torch.Tensor] = None,
        output_dict: bool = False,
        **_: object,
    ):
        if assist_features is None:
            raise ValueError("assist_features are required for LACONIC")

        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        assist_features = F.normalize(assist_features, dim=-1)

        all_image, all_text = gather_features(
            image_features,
            text_features,
            local_loss=False,
            gather_with_grad=self.gather_with_grad,
            rank=self.rank,
            world_size=self.world_size,
            use_horovod=self.use_horovod,
        )
        all_assist = gather_assist_features(
            assist_features,
            local_loss=False,
            gather_with_grad=False,
            rank=self.rank,
            world_size=self.world_size,
            use_horovod=self.use_horovod,
        )

        logits = logit_scale * (all_image @ all_text.transpose(0, 1))
        labels = self._labels(logits.device, logits.shape[0])
        clip_loss = 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels)
        )

        crs = crs_from_features(all_assist, k=self.hrg_k, tau=self.spectral_tau)
        image_relation = all_image @ all_image.transpose(0, 1)
        text_relation = all_text @ all_text.transpose(0, 1)
        image_gw = pot_entropic_gromov_wasserstein(
            image_relation,
            crs,
            epsilon=self.gw_epsilon,
            iterations=self.gw_iterations,
        )
        text_gw = pot_entropic_gromov_wasserstein(
            text_relation,
            crs,
            epsilon=self.gw_epsilon,
            iterations=self.gw_iterations,
        )

        if output_dict:
            return {
                "clip_loss": clip_loss,
                "laconic_image_gw_loss": self.laconic_weight * image_gw,
                "laconic_text_gw_loss": self.laconic_weight * text_gw,
            }
        return clip_loss + self.laconic_weight * (image_gw + text_gw)


class GESSLoss(LaconicLoss):
    """Alias retained for checkpoint and script compatibility."""


class GESSLossPartialUB(LaconicLoss):
    """Alias retained for checkpoint and script compatibility."""
