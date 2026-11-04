# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified by F. Hamann (TU Berlin) and SongXiaokai (NUDT)
# SEPT ablation: Schur-style marginalized sliding-window prior.

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core.model_utils import sample_features4d, sample_features5d
from .core.embeddings import get_2d_embedding, get_1d_sincos_pos_embed_from_grid, get_2d_sincos_pos_embed
from .core.cotracker.blocks import Mlp, BasicEncoder, AttnBlock, CorrBlock, Attention


class EventImportanceWeighter(nn.Module):
    def __init__(self, num_channels, hidden_dim=8, downsample=4, strength=1.0, normalize=False):
        super().__init__()
        if num_channels < 1 or hidden_dim < 1 or downsample < 1: raise ValueError("invalid event weighting dimensions")
        if not 0.0 <= strength <= 1.0: raise ValueError("event_weight_strength must be in [0,1]")
        self.num_channels, self.downsample, self.strength, self.normalize = int(num_channels), int(downsample), float(strength), bool(normalize)
        self.spatial_net = nn.Sequential(nn.Conv3d(3, hidden_dim, 3, padding=1), nn.GELU(), nn.Conv3d(hidden_dim, 1, 1))
        ch = max(hidden_dim, num_channels)
        self.channel_net = nn.Sequential(nn.Linear(2 * num_channels, ch), nn.GELU(), nn.Linear(ch, num_channels))
        nn.init.zeros_(self.spatial_net[-1].weight); nn.init.zeros_(self.spatial_net[-1].bias)
        nn.init.zeros_(self.channel_net[-1].weight); nn.init.zeros_(self.channel_net[-1].bias)

    def forward(self, video, return_weights=False):
        if video.ndim != 5 or video.shape[2] != self.num_channels: raise ValueError("video must be [B,T,C,H,W] with configured C")
        _, T, _, H, W = video.shape
        x = video.permute(0, 2, 1, 3, 4)
        signed, magnitude = x.mean(1, keepdim=True), x.abs().mean(1, keepdim=True)
        temporal = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(1, keepdim=True)
        temporal = F.pad(temporal, (0, 0, 0, 0, 1, 0))
        summary = torch.cat([signed, magnitude, temporal], 1)
        if self.downsample > 1:
            summary = F.avg_pool3d(summary, (1, self.downsample, self.downsample), (1, self.downsample, self.downsample), ceil_mode=True)
        spatial_logits = self.spatial_net(summary)
        if spatial_logits.shape[-3:] != (T, H, W):
            spatial_logits = F.interpolate(spatial_logits, size=(T, H, W), mode="trilinear", align_corners=False)
        spatial_logits = spatial_logits.permute(0, 2, 1, 3, 4)
        stats = torch.cat([video.mean((-1, -2)), video.abs().mean((-1, -2))], -1)
        channel_logits = self.channel_net(stats)[..., None, None]
        weights = 1.0 + self.strength * torch.tanh(spatial_logits + channel_logits)
        if self.normalize:
            active = (video != 0).to(video.dtype); count = active.sum((2, 3, 4), keepdim=True)
            active_mean = (weights * active).sum((2, 3, 4), keepdim=True) / count.clamp_min(1.0)
            dense_mean = weights.mean((2, 3, 4), keepdim=True)
            weights = weights / torch.where(count > 0, active_mean, dense_mean).clamp_min(1e-4)

        stats = {
            "event_weight_mean": weights.detach().mean(), "event_weight_std": weights.detach().std(unbiased=False),
            "event_weight_min": weights.detach().amin(), "event_weight_max": weights.detach().amax(),
        }
        if return_weights:
            stats["event_weights"] = weights.detach()

        return video * weights, (weights - 1).square().mean(), stats



class MarginalizedWindowPrior(nn.Module):
    """Schur-style prior over the overlap states of two sliding windows.

    A quadratic local trajectory model is built for one window:
        E(q) = 0.5 * obs_weight * ||q||^2 + 0.5 * smooth_weight * ||D2 q||^2
    where q is a perturbation around the previous window solution. The old
    half is analytically marginalized and the Schur complement is retained as
    an information matrix over the overlap half. The module has no trainable
    parameters; buffers are non-persistent so baseline checkpoints stay shape-
    compatible.

    In the next window, a preconditioned gradient step on this marginalized
    prior is added to every coordinate refinement. The converged overlap track
    features are also carried forward. Visibility is stored in two forms:
    ``vis_logits`` for recurrent state initialization and ``vis_prob`` only for
    prior-confidence weighting. Past state is detached by default, matching
    the semantics of marginalization rather than full BPTT.
    """
    def __init__(self, window_len=8, step=None, obs_weight=1.0, smooth_weight=1.0,
                 update_weight=0.25, confidence_floor=0.10, detach_state=True,
                 use_velocity_init=True, velocity_clip=4.0, use_feature_memory=False):
        super().__init__()
        self.window_len = int(window_len); self.step = int(window_len // 2 if step is None else step)
        self.overlap = self.window_len - self.step
        if self.window_len < 2 or not 1 <= self.step < self.window_len: raise ValueError("invalid window_len/step")
        if obs_weight <= 0 or smooth_weight < 0 or update_weight < 0: raise ValueError("invalid marginal prior weights")
        if not 0 <= confidence_floor <= 1 or velocity_clip < 0: raise ValueError("invalid confidence_floor/velocity_clip")
        self.update_weight, self.confidence_floor = float(update_weight), float(confidence_floor)
        self.detach_state, self.use_velocity_init = bool(detach_state), bool(use_velocity_init)
        self.velocity_clip, self.use_feature_memory = float(velocity_clip), bool(use_feature_memory)

        D = torch.zeros(max(self.window_len - 2, 0), self.window_len, dtype=torch.float32)
        for i in range(self.window_len - 2):
            D[i, i], D[i, i + 1], D[i, i + 2] = 1.0, -2.0, 1.0
        H = float(obs_weight) * torch.eye(self.window_len, dtype=torch.float32)
        if D.numel(): H = H + float(smooth_weight) * (D.T @ D)
        m, r = self.step, self.overlap
        Hmm, Hmr, Hrm, Hrr = H[:m, :m], H[:m, m:], H[m:, :m], H[m:, m:]
        precision = Hrr - Hrm @ torch.linalg.solve(Hmm, Hmr)
        precision = 0.5 * (precision + precision.T)
        diag = torch.diagonal(precision).clamp_min(1e-6)
        self.register_buffer("precision", precision, persistent=False)
        self.register_buffer("diag", diag, persistent=False)

    def _detach(self, x): return x.detach() if self.detach_state else x

    def build(self, coords, track_feat, vis_logits):
        if coords.shape[1] != self.window_len or track_feat.shape[1] != self.window_len: raise ValueError("prior source must be one full window")
        c = self._detach(coords)
        f = self._detach(track_feat)
        v_logits = self._detach(vis_logits)
        v_prob = torch.sigmoid(v_logits)
        overlap_coords = c[:, self.step:]
        overlap_feat = f[:, self.step:]
        overlap_vis_logits = v_logits[:, self.step:]
        overlap_vis_prob = v_prob[:, self.step:]
        velocity = c[:, -1] - c[:, -2]
        if self.velocity_clip > 0:
            norm = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True).clamp_min(1e-8)
            velocity = velocity * (self.velocity_clip / norm).clamp(max=1.0)
        return {
            "coords": overlap_coords,
            "features": overlap_feat,
            "vis_logits": overlap_vis_logits,
            "vis_prob": overlap_vis_prob,
            "velocity": velocity,
        }

    def initialize_next(self, coords_init, vis_init, base_track_feat, prior, copy_mask):
        B, S, N, _ = coords_init.shape
        if S != self.window_len or copy_mask.shape != (B, 1, N, 1): raise ValueError("invalid initialization shapes")
        K, Fh = self.overlap, self.step
        if self.use_velocity_init:
            t = torch.arange(1, Fh + 1, device=coords_init.device, dtype=coords_init.dtype).view(1, Fh, 1, 1)
            future_coords = prior["coords"][:, -1:] + t * prior["velocity"][:, None]
        else:
            future_coords = prior["coords"][:, -1:].expand(-1, Fh, -1, -1)
        carried_coords = torch.cat([prior["coords"], future_coords], 1)

        # vis_init is a LOGIT state. Keep the carried state in logit units.
        # vis_prob is reserved exclusively for confidence weighting.
        future_vis_logits = prior["vis_logits"][:, -1:].expand(-1, Fh, -1)
        carried_vis_logits = torch.cat([prior["vis_logits"], future_vis_logits], 1)[..., None]

        mask = copy_mask.expand(B, S, N, 1)
        coords_init = torch.where(mask, carried_coords.to(coords_init.dtype), coords_init)
        vis_init = torch.where(mask, carried_vis_logits.to(vis_init.dtype), vis_init)

        if self.use_feature_memory:
            future_feat = prior["features"][:, -1:].expand(-1, Fh, -1, -1)
            carried_feat = torch.cat([prior["features"], future_feat], 1)
            track_feat = torch.where(mask, carried_feat.to(base_track_feat.dtype), base_track_feat)
        else:
            track_feat = base_track_feat
        return coords_init, vis_init, track_feat

    def correction(self, coords, prior, prior_mask):
        """Return a full-window correction and diagnostics."""
        B, S, N, _ = coords.shape
        if S != self.window_len or prior_mask.shape != (B, self.overlap, N): raise ValueError("invalid prior correction shapes")
        residual = coords[:, :self.overlap] - prior["coords"].to(coords.dtype)
        mask = prior_mask.to(coords.dtype)
        residual_masked = residual * mask[..., None]
        P = self.precision.to(device=coords.device, dtype=coords.dtype)
        grad = torch.einsum("ij,bjnd->bind", P, residual_masked)
        precond = grad / self.diag.to(device=coords.device, dtype=coords.dtype).view(1, self.overlap, 1, 1)
        confidence = self.confidence_floor + (1.0 - self.confidence_floor) * prior["vis_prob"].to(coords.dtype)
        corr_overlap = -self.update_weight * precond * confidence[..., None] * mask[..., None]
        correction = torch.zeros_like(coords); correction[:, :self.overlap] = corr_overlap

        weighted_grad = grad * confidence[..., None]
        denom = (mask.sum() * coords.shape[-1]).clamp_min(1.0)
        energy = 0.5 * (residual_masked * weighted_grad).sum() / denom
        norms = torch.linalg.vector_norm(corr_overlap.detach(), dim=-1)
        selected = norms.masked_select(prior_mask)
        if selected.numel():
            norm_mean, norm_max = selected.mean(), selected.amax()
        else:
            norm_mean = norm_max = coords.new_zeros(())
        conf_mean = (confidence * mask).sum() / mask.sum().clamp_min(1.0)
        return correction, energy, norm_mean, norm_max, conf_mean


class SEPT(nn.Module):
    def __init__(self, window_len=8, stride=4, add_space_attn=True, num_virtual_tracks=64,
                 model_resolution=(512, 512), cache_features=False, num_in_channels=3,
                 use_event_weighting=False, event_weight_hidden=8, event_weight_downsample=4,
                 event_weight_strength=1.0, event_weight_normalize=True,
                 use_marginalized_prior=False, marginal_obs_weight=1.0, marginal_smooth_weight=1.0,
                 marginal_update_weight=0.25, marginal_confidence_floor=0.10,
                 marginal_detach_state=True, marginal_velocity_init=True, marginal_velocity_clip=4.0,
                 marginal_feature_memory=False, **kwargs):
        super().__init__()
        if window_len < 2 or stride < 1: raise ValueError("window_len >=2 and stride >=1 required")
        if len(model_resolution) != 2 or any(x < 1 for x in model_resolution): raise ValueError("invalid model_resolution")
        if any(x % stride != 0 for x in model_resolution): raise ValueError("model_resolution must be divisible by stride")
        if num_in_channels < 1: raise ValueError("num_in_channels must be >=1")
        self.window_len, self.stride, self.hidden_dim, self.latent_dim = int(window_len), int(stride), 256, 128
        self.add_space_attn, self.num_in_channels = bool(add_space_attn), int(num_in_channels)
        self.use_event_weighting, self.use_marginalized_prior = bool(use_event_weighting), bool(use_marginalized_prior)
        self.extra_config = dict(kwargs)

        self.event_weighter = EventImportanceWeighter(
            num_in_channels, event_weight_hidden, event_weight_downsample, event_weight_strength, event_weight_normalize
        ) if self.use_event_weighting else None
        self.marginal_prior = MarginalizedWindowPrior(
            window_len=window_len, step=window_len // 2, obs_weight=marginal_obs_weight,
            smooth_weight=marginal_smooth_weight, update_weight=marginal_update_weight,
            confidence_floor=marginal_confidence_floor, detach_state=marginal_detach_state,
            use_velocity_init=marginal_velocity_init, velocity_clip=marginal_velocity_clip,
            use_feature_memory=marginal_feature_memory,
        ) if self.use_marginalized_prior else None

        self.fnet = BasicEncoder(output_dim=self.latent_dim, input_dim=num_in_channels)
        self.num_virtual_tracks, self.model_resolution = int(num_virtual_tracks), tuple(int(x) for x in model_resolution)
        self.cache_features, self.input_dim = bool(cache_features), 456
        self.updateformer = EfficientUpdateFormer(
            space_depth=6, time_depth=6, input_dim=self.input_dim, hidden_size=384,
            output_dim=self.latent_dim + 2, mlp_ratio=4.0, add_space_attn=add_space_attn,
            num_virtual_tracks=num_virtual_tracks,
        )
        time_grid = torch.linspace(0, window_len - 1, window_len).reshape(1, window_len, 1)
        self.register_buffer("time_emb", get_1d_sincos_pos_embed_from_grid(self.input_dim, time_grid[0]), persistent=False)
        self.register_buffer("pos_emb", get_2d_sincos_pos_embed(
            embed_dim=self.input_dim, grid_size=(model_resolution[0] // stride, model_resolution[1] // stride)
        ), persistent=False)
        self.norm = nn.GroupNorm(1, self.latent_dim)
        self.track_feat_updater = nn.Sequential(nn.Linear(self.latent_dim, self.latent_dim), nn.GELU())
        self.vis_predictor = nn.Linear(self.latent_dim, 1)

    def forward_window(self, fmaps, coords, track_feat, vis, track_mask, attention_mask,
                       prior=None, prior_mask=None, iters=4):
        if iters < 1: raise ValueError("iters must be >=1")
        if track_mask is None or attention_mask is None or track_feat is None or vis is None: raise ValueError("window state is required")
        B, S_init, N, _ = track_mask.shape; fB, S = fmaps.shape[:2]
        if fB != B or S_init > S or attention_mask.shape != (B, S, N): raise ValueError("inconsistent window shapes")
        track_mask = F.pad(track_mask, (0, 0, 0, 0, 0, S - S_init), "constant")
        track_mask_vis = torch.cat([track_mask.to(vis.dtype), vis], -1).permute(0, 2, 1, 3).reshape(B * N, S, 2)
        corr_block = CorrBlock(fmaps, num_levels=4, radius=3, padding_mode="border")
        sampled_pos_emb = sample_features4d(self.pos_emb.repeat(B, 1, 1, 1), coords[:, 0]).reshape(B * N, self.input_dim).unsqueeze(1)

        coord_preds, prior_energies, prior_norm_means, prior_norm_maxes, prior_conf_means = [], [], [], [], []
        for _ in range(iters):
            coords = coords.detach()
            corr_block.corr(track_feat)
            fcorrs = corr_block.sample(coords)
            flows = (coords - coords[:, 0:1]).permute(0, 2, 1, 3).reshape(B * N, S, 2)
            flow_emb = get_2d_embedding(flows, 64, cat_coords=True)
            feat_tokens = track_feat.permute(0, 2, 1, 3).reshape(B * N, S, self.latent_dim)
            x = torch.cat([flow_emb, fcorrs, feat_tokens, track_mask_vis], 2) + sampled_pos_emb + self.time_emb
            delta = self.updateformer(x.view(B, N, S, -1), attention_mask.reshape(B * S, N))
            delta_coords = delta[..., :2].permute(0, 2, 1, 3)
            coords = coords + delta_coords

            if self.marginal_prior is not None and prior is not None:
                correction, energy, nmean, nmax, cmean = self.marginal_prior.correction(coords, prior, prior_mask)
                coords = coords + correction
                prior_energies.append(energy); prior_norm_means.append(nmean); prior_norm_maxes.append(nmax); prior_conf_means.append(cmean)

            coord_preds.append(coords * self.stride)
            delta_feats = delta[..., 2:].reshape(B * N * S, self.latent_dim)
            old_feat = track_feat.permute(0, 2, 1, 3).reshape(B * N * S, self.latent_dim)
            track_feat = (self.track_feat_updater(self.norm(delta_feats)) + old_feat).reshape(B, N, S, self.latent_dim).permute(0, 2, 1, 3)

        features_at_coords = corr_block.sample_fmap(coords) if self.cache_features else None
        vis_pred = self.vis_predictor(track_feat).reshape(B, S, N)
        z = coords.new_zeros(())
        aux = {
            "marginal_prior_reg": torch.stack(prior_energies).mean() if prior_energies else z,
            "marginal_correction_norm_mean": torch.stack(prior_norm_means).mean() if prior_norm_means else z,
            "marginal_correction_norm_max": torch.stack(prior_norm_maxes).amax() if prior_norm_maxes else z,
            "marginal_confidence_mean": torch.stack(prior_conf_means).mean() if prior_conf_means else z,
        }
        return coord_preds, vis_pred, features_at_coords, track_feat, aux

    def get_track_feat(self, fmaps, queried_frames, queried_coords):
        return sample_features5d(fmaps, torch.cat([queried_frames[:, None, :, None], queried_coords[:, None]], -1))

    def init_video_online_processing(self):
        self.online_ind = 0; self.online_track_feat = None; self.online_coords_predicted = None; self.online_vis_predicted = None; self.online_marginal_prior = None

    @staticmethod
    def _mean_or_zero(values, reference): return torch.stack(values).mean() if values else reference.new_zeros(())

    def forward(self, video, queries, iters=4, is_train=False, is_online=False, gt_flow=None):
        del gt_flow
        if video.ndim != 5 or queries.ndim != 3 or queries.shape[-1] != 3: raise ValueError("video=[B,T,C,H,W], queries=[B,N,3] required")
        if video.shape[0] != queries.shape[0] or video.device != queries.device: raise ValueError("video/queries batch or device mismatch")
        if iters < 1: raise ValueError("iters must be >=1")
        B, T, C, H, W = video.shape; _, N, _ = queries.shape; S, device = self.window_len, queries.device
        if T < 1 or C != self.num_in_channels or H % self.stride or W % self.stride: raise ValueError("invalid video shape/channels/stride")
        if is_online and self.cache_features: raise ValueError("cache_features unsupported online")
        if is_online:
            if not hasattr(self, "online_ind"): raise RuntimeError("Call init_video_online_processing() first")
            if is_train or T != S: raise ValueError("online mode requires inference and T==window_len")

        queried_frames = queries[..., 0].long()
        if torch.any(queried_frames < 0) or (not is_online and torch.any(queried_frames >= T)): raise ValueError("query frame outside sequence")
        queried_coords = queries[..., 1:] / self.stride

        event_weight_reg, event_weight_stats = video.new_zeros(()), {}
        if self.event_weighter is not None: video, event_weight_reg, event_weight_stats = self.event_weighter(video)

        coords_predicted = torch.zeros((B, T, N, 2), device=device, dtype=queried_coords.dtype)
        vis_predicted = torch.zeros((B, T, N), device=device, dtype=video.dtype)
        features_at_coords = torch.zeros((B, T, N, 4 * self.latent_dim), device=device, dtype=video.dtype) if self.cache_features else None
        step = S // 2; overlap = S - step
        if step < 1: raise ValueError("window_len must yield positive half-window step")
        if is_online:
            if self.online_coords_predicted is None:
                self.online_coords_predicted, self.online_vis_predicted = coords_predicted, vis_predicted
            else:
                coords_predicted = F.pad(self.online_coords_predicted, (0, 0, 0, 0, 0, step), "constant")
                vis_predicted = F.pad(self.online_vis_predicted, (0, 0, 0, step), "constant")

        all_coords_predictions, all_vis_predictions = [], []
        prior_regs, prior_corr_means, prior_corr_maxes, prior_conf_means = [], [], [], []
        pad = S - T if is_online else (S - T % S) % S
        video = F.pad(video.reshape(B, 1, T, C * H * W), (0, 0, 0, pad), "replicate").reshape(B, -1, C, H, W)
        flat_fmaps = self.fnet(video.reshape(-1, C, H, W))
        expected = (H // self.stride, W // self.stride)
        if tuple(flat_fmaps.shape[-2:]) != expected: raise RuntimeError(f"Encoder stride mismatch: expected {expected}, got {tuple(flat_fmaps.shape[-2:])}")
        fmaps = flat_fmaps.reshape(B, -1, self.latent_dim, *expected)

        base_track_feat = self.get_track_feat(
            fmaps, queried_frames - self.online_ind if is_online else queried_frames, queried_coords
        ).repeat(1, S, 1, 1)
        if is_online:
            sample_frames = queried_frames[:, None, :, None]
            left, right = (0 if self.online_ind == 0 else self.online_ind + step), self.online_ind + S
            sample_mask = (sample_frames >= left) & (sample_frames < right)
            if self.online_track_feat is None: self.online_track_feat = torch.zeros_like(base_track_feat, device=device)
            self.online_track_feat += base_track_feat * sample_mask
            base_track_feat = self.online_track_feat.clone()

        num_windows = (max(T - S, 0) + step - 1) // step + 1
        indices = [self.online_ind] if is_online else range(0, step * num_windows, step)
        coords_init = queried_coords.reshape(B, 1, N, 2).expand(B, S, N, 2).float()
        vis_init = torch.full((B, S, N, 1), 10.0, device=device, dtype=video.dtype)
        previous_prior = self.online_marginal_prior if is_online else None

        for ind in indices:
            track_feat_init = base_track_feat
            if ind > 0:
                copy_over = (queried_frames < ind + overlap)[:, None, :, None]
                if self.marginal_prior is not None and previous_prior is not None:
                    coords_init, vis_init, track_feat_init = self.marginal_prior.initialize_next(
                        coords_init, vis_init, base_track_feat, previous_prior, copy_over
                    )
                else:
                    coords_prev = F.pad(coords_predicted[:, ind:ind + overlap] / self.stride, (0, 0, 0, 0, 0, step), "replicate")
                    vis_prev = F.pad(vis_predicted[:, ind:ind + overlap, :, None].clone(), (0, 0, 0, 0, 0, step), "replicate")
                    coords_init = torch.where(copy_over.expand_as(coords_init), coords_prev, coords_init)
                    vis_init = torch.where(copy_over.expand_as(vis_init), vis_prev, vis_init)

            attention_mask = (queried_frames < ind + S).reshape(B, 1, N).repeat(1, S, 1)
            frame_ids = torch.arange(ind, ind + S, device=device)[None, :, None, None]
            track_mask = (queried_frames[:, None, :, None] <= frame_ids).contiguous()
            if ind > 0: track_mask[:, :overlap] = False

            prior_mask = None
            if self.marginal_prior is not None and previous_prior is not None:
                overlap_frames = torch.arange(ind, ind + overlap, device=device)[None, :, None]
                prior_mask = queried_frames[:, None, :] <= overlap_frames
                if not is_online: prior_mask = prior_mask & (overlap_frames < T)

            coords, vis, features, converged_track_feat, aux = self.forward_window(
                fmaps=fmaps if is_online else fmaps[:, ind:ind + S],
                coords=coords_init, track_feat=attention_mask.unsqueeze(-1) * track_feat_init,
                vis=vis_init, track_mask=track_mask, attention_mask=attention_mask,
                prior=previous_prior, prior_mask=prior_mask, iters=iters,
            )

            S_trimmed = T if is_online else min(T - ind, S)
            coords_predicted[:, ind:ind + S] = coords[-1][:, :S_trimmed]
            vis_predicted[:, ind:ind + S] = vis[:, :S_trimmed]
            if self.cache_features: features_at_coords[:, ind:ind + S] = features[:, :S_trimmed]
            if is_train:
                all_coords_predictions.append([c[:, :S_trimmed] for c in coords])
                all_vis_predictions.append(torch.sigmoid(vis[:, :S_trimmed]))

            if self.marginal_prior is not None:
                previous_prior = self.marginal_prior.build(coords[-1] / self.stride, converged_track_feat, vis)
                prior_regs.append(aux["marginal_prior_reg"])
                prior_corr_means.append(aux["marginal_correction_norm_mean"])
                prior_corr_maxes.append(aux["marginal_correction_norm_max"])
                prior_conf_means.append(aux["marginal_confidence_mean"])

        if is_online:
            self.online_ind += step; self.online_coords_predicted, self.online_vis_predicted = coords_predicted, vis_predicted
            self.online_marginal_prior = previous_prior

        vis_predicted = torch.sigmoid(vis_predicted)
        train_data = (
            all_coords_predictions, all_vis_predictions,
            queried_frames[:, None] <= torch.arange(T, device=device)[None, :, None]
        ) if is_train else None
        result = {
            "coords_predicted": coords_predicted, "vis_predicted": vis_predicted, "train_data": train_data,
            "event_weight_reg": event_weight_reg,
            "marginal_prior_reg": self._mean_or_zero(prior_regs, video),
            "marginal_correction_norm_mean": self._mean_or_zero(prior_corr_means, video).detach(),
            "marginal_correction_norm_max": torch.stack(prior_corr_maxes).amax().detach() if prior_corr_maxes else video.new_zeros(()),
            "marginal_confidence_mean": self._mean_or_zero(prior_conf_means, video).detach(),
        }
        result.update(event_weight_stats)
        if self.cache_features: result["features_at_coords"] = features_at_coords
        return result


class EfficientUpdateFormer(nn.Module):
    def __init__(self, space_depth=6, time_depth=6, input_dim=320, hidden_size=384, num_heads=8,
                 output_dim=130, mlp_ratio=4.0, add_space_attn=True, num_virtual_tracks=64):
        super().__init__()
        if time_depth < 1 or num_heads < 1 or hidden_size % num_heads: raise ValueError("invalid transformer dimensions")
        if num_virtual_tracks < 0: raise ValueError("num_virtual_tracks must be >=0")
        if add_space_attn and (space_depth < 1 or num_virtual_tracks < 1 or time_depth < space_depth or time_depth % space_depth):
            raise ValueError("invalid spatial-attention schedule")
        self.out_channels, self.num_heads, self.hidden_size = 2, int(num_heads), int(hidden_size)
        self.add_space_attn = bool(add_space_attn)
        self.input_transform = nn.Linear(input_dim, hidden_size)
        self.flow_head = nn.Linear(hidden_size, output_dim)
        self.num_virtual_tracks = int(num_virtual_tracks)
        self.virtual_tracks = nn.Parameter(torch.randn(1, num_virtual_tracks, 1, hidden_size))
        self.time_blocks = nn.ModuleList([AttnBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, attn_class=Attention) for _ in range(time_depth)])
        if add_space_attn:
            self.space_attn_interval = time_depth // space_depth
            self.space_virtual_blocks = nn.ModuleList([AttnBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, attn_class=Attention) for _ in range(space_depth)])
            self.space_point2virtual_blocks = nn.ModuleList([CrossAttnBlock(hidden_size, hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(space_depth)])
            self.space_virtual2point_blocks = nn.ModuleList([CrossAttnBlock(hidden_size, hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(space_depth)])
        else:
            self.space_attn_interval = None
        self.initialize_weights()

    def initialize_weights(self):
        def init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.constant_(m.bias, 0)
        self.apply(init)

    def forward(self, input_tensor, mask=None):
        if input_tensor.ndim != 4: raise ValueError("input_tensor must be [B,N,T,C]")
        tokens = self.input_transform(input_tensor)
        B, num_points, T, _ = tokens.shape
        if mask is not None:
            if mask.shape != (B * T, num_points): raise ValueError(f"mask must be {(B*T,num_points)}")
            mask = mask.to(device=tokens.device, dtype=torch.bool)
        if self.add_space_attn: tokens = torch.cat([tokens, self.virtual_tracks.repeat(B, 1, T, 1)], 1)
        total_tracks, spatial_idx = tokens.shape[1], 0
        for time_idx, time_block in enumerate(self.time_blocks):
            tokens = time_block(tokens.contiguous().view(B * total_tracks, T, -1)).view(B, total_tracks, T, -1)
            if self.add_space_attn and time_idx % self.space_attn_interval == 0:
                space = tokens.permute(0, 2, 1, 3).contiguous().view(B * T, total_tracks, -1)
                points, virtual = space[:, :num_points], space[:, num_points:]
                virtual = self.space_virtual2point_blocks[spatial_idx](virtual, points, context_mask=mask)
                virtual = self.space_virtual_blocks[spatial_idx](virtual)
                points = self.space_point2virtual_blocks[spatial_idx](points, virtual, query_mask=mask)
                tokens = torch.cat([points, virtual], 1).view(B, T, total_tracks, -1).permute(0, 2, 1, 3)
                spatial_idx += 1
        if self.add_space_attn and spatial_idx != len(self.space_virtual_blocks): raise RuntimeError("spatial-block scheduling error")
        return self.flow_head(tokens[:, :num_points])


class CrossAttnBlock(nn.Module):
    def __init__(self, hidden_size, context_dim, num_heads=1, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_context = nn.LayerNorm(context_dim)
        self.cross_attn = Attention(hidden_size, context_dim=context_dim, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=hidden_size, hidden_features=int(hidden_size * mlp_ratio),
                       act_layer=lambda: nn.GELU(approximate="tanh"), drop=0)

    def forward(self, x, context, query_mask=None, context_mask=None, mask=None):
        if x.ndim != 3 or context.ndim != 3 or x.shape[0] != context.shape[0]: raise ValueError("invalid cross-attention tensors")
        B, Q, _ = x.shape; K = context.shape[1]; original_x = x; attn_bias = None; has_valid_context = None
        if mask is not None:
            if query_mask is not None or context_mask is not None: raise ValueError("use explicit mask roles")
            width = mask.shape[1] if mask.ndim == 2 else None
            if (width == Q) == (width == K): raise ValueError("legacy mask is ambiguous")
            query_mask, context_mask = (mask, None) if width == Q else (None, mask)
        if query_mask is not None:
            if query_mask.shape != (B, Q): raise ValueError("invalid query_mask")
            query_mask = query_mask.to(device=x.device, dtype=torch.bool)
        if context_mask is not None:
            if context_mask.shape != (B, K): raise ValueError("invalid context_mask")
            context_mask = context_mask.to(device=x.device, dtype=torch.bool)
            attn_bias = torch.zeros((B, self.cross_attn.heads, Q, K), device=x.device, dtype=x.dtype)
            attn_bias = attn_bias.masked_fill(~context_mask[:, None, None, :], -torch.finfo(x.dtype).max)
            has_valid_context = context_mask.any(1, keepdim=True).unsqueeze(-1)
        update = self.cross_attn(self.norm1(x), context=self.norm_context(context), attn_bias=attn_bias)
        if has_valid_context is not None: update = update * has_valid_context.to(update.dtype)
        y = x + update; y = y + self.mlp(self.norm2(y))
        return torch.where(query_mask.unsqueeze(-1), y, original_x) if query_mask is not None else y
