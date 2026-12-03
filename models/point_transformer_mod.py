from collections import deque
 
import torch
import torch.nn as nn
import einops
import pointops
 
# from pointcept.models.builder import MODELS
import sys
sys.path.insert(0, "../Pointcept")
from pointcept.models.builder import MODELS

# from .utils import LayerNorm1d
from pointcept.models.point_transformer.utils import LayerNorm1d
 
 
# --------------------------------------------------------------- attention --
 
class ExtendedPointTransformerLayer(nn.Module):
    def __init__(self, in_planes, out_planes, share_planes=8, nsample=16,
                 temporal=False, temporal_nsample=8):
        super().__init__()
        self.out_planes = out_planes
        self.share_planes = share_planes
        self.nsample = nsample
        self.temporal = temporal
        self.temporal_nsample = temporal_nsample
 
        # spatial branch (as PTv1)
        self.linear_q = nn.Linear(in_planes, out_planes)
        self.linear_k = nn.Linear(in_planes, out_planes)
        self.linear_v = nn.Linear(in_planes, out_planes)
        self.linear_p = nn.Sequential(
            nn.Linear(3, 3), LayerNorm1d(3), nn.ReLU(inplace=True), nn.Linear(3, out_planes)
        )
        self.linear_w = nn.Sequential(
            LayerNorm1d(out_planes),
            nn.ReLU(inplace=True),
            nn.Linear(out_planes, out_planes // share_planes),
            LayerNorm1d(out_planes // share_planes),
            nn.ReLU(inplace=True),
            nn.Linear(out_planes // share_planes, out_planes // share_planes),
        )
        self.softmax = nn.Softmax(dim=1)
 
        # temporal branch: own k/v projections and own position encoding (xyz offset + age)
        if temporal:
            self.t_linear_k = nn.Linear(in_planes, out_planes)
            self.t_linear_v = nn.Linear(in_planes, out_planes)
            self.t_linear_p = nn.Sequential(
                nn.Linear(4, 4), LayerNorm1d(4), nn.ReLU(inplace=True), nn.Linear(4, out_planes)
            )
            # learned prior on how much to trust temporal keys (starts below spatial)
            self.t_bias = nn.Parameter(torch.full((out_planes // share_planes,), -1.0))
 
    def _memory_ok(self, memory, o):
        if not self.temporal or memory is None:
            return False
        mo = memory["offset"]
        if mo.numel() != o.numel():
            return False
        counts = torch.diff(mo.long(), prepend=mo.new_zeros(1).long())
        return bool((counts >= self.temporal_nsample).all())
 
    def forward(self, pxo, memory=None) -> torch.Tensor:
        p, x, o = pxo  # (n, 3), (n, c), (b)
        x_q, x_k, x_v = self.linear_q(x), self.linear_k(x), self.linear_v(x)
 
        x_k, idx = pointops.knn_query_and_group(
            x_k, p, o, new_xyz=p, new_offset=o, nsample=self.nsample, with_xyz=True
        )
        x_v, _ = pointops.knn_query_and_group(
            x_v, p, o, new_xyz=p, new_offset=o, idx=idx, nsample=self.nsample, with_xyz=False
        )
        p_r, x_k = x_k[:, :, 0:3], x_k[:, :, 3:]
        p_r = self.linear_p(p_r)
        rel = x_k - x_q.unsqueeze(1) + p_r  # (n, ns, c)
        val = x_v + p_r  # (n, ns, c)
 
        use_t = self._memory_ok(memory, o)
        if use_t:
            mp, mx, mo, mdt = memory["coord"], memory["feat"], memory["offset"], memory["dt"]
            tn = self.temporal_nsample
            tk_in = torch.cat([self.t_linear_k(mx), mdt], dim=1)  # age rides as a channel
            tk, tidx = pointops.knn_query_and_group(
                tk_in, mp, mo, new_xyz=p, new_offset=o, nsample=tn, with_xyz=True
            )
            tv, _ = pointops.knn_query_and_group(
                self.t_linear_v(mx), mp, mo, new_xyz=p, new_offset=o,
                idx=tidx, nsample=tn, with_xyz=False,
            )
            t_rel_xyz, tk, t_age = tk[:, :, 0:3], tk[:, :, 3:-1], tk[:, :, -1:]
            t_pos = self.t_linear_p(torch.cat([t_rel_xyz, t_age], dim=-1))
            rel = torch.cat([rel, tk - x_q.unsqueeze(1) + t_pos], dim=1)  # (n, ns+tn, c)
            val = torch.cat([val, tv + t_pos], dim=1)
 
        logits = self.linear_w(rel)  # (n, ns[+tn], c/share)
        if use_t:
            ns = self.nsample
            logits = torch.cat([logits[:, :ns], logits[:, ns:] + self.t_bias], dim=1)
        w = self.softmax(logits)  # ONE softmax across spatial + temporal keys
 
        x = torch.einsum(
            "n t s i, n t i -> n s i",
            einops.rearrange(val, "n t (s i) -> n t s i", s=self.share_planes),
            w,
        )
        return einops.rearrange(x, "n s i -> n (s i)")
 
 
# --------------------------------------------------------------- transitions --
# (unchanged from point_transformer_seg.py)
 
class TransitionDown(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1, nsample=16):
        super().__init__()
        self.stride, self.nsample = stride, nsample
        if stride != 1:
            self.linear = nn.Linear(3 + in_planes, out_planes, bias=False)
            self.pool = nn.MaxPool1d(nsample)
        else:
            self.linear = nn.Linear(in_planes, out_planes, bias=False)
        self.bn = nn.BatchNorm1d(out_planes)
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, pxo):
        p, x, o = pxo
        if self.stride != 1:
            n_o, count = [o[0].item() // self.stride], o[0].item() // self.stride
            for i in range(1, o.shape[0]):
                count += (o[i].item() - o[i - 1].item()) // self.stride
                n_o.append(count)
            n_o = torch.cuda.IntTensor(n_o)
            idx = pointops.farthest_point_sampling(p, o, n_o)
            n_p = p[idx.long(), :]
            x, _ = pointops.knn_query_and_group(
                x, p, offset=o, new_xyz=n_p, new_offset=n_o, nsample=self.nsample, with_xyz=True
            )
            x = self.relu(self.bn(self.linear(x).transpose(1, 2).contiguous()))
            x = self.pool(x).squeeze(-1)
            p, o = n_p, n_o
        else:
            x = self.relu(self.bn(self.linear(x)))
        return [p, x, o]
 
 
class TransitionUp(nn.Module):
    def __init__(self, in_planes, out_planes=None):
        super().__init__()
        if out_planes is None:
            self.linear1 = nn.Sequential(
                nn.Linear(2 * in_planes, in_planes), nn.BatchNorm1d(in_planes), nn.ReLU(inplace=True)
            )
            self.linear2 = nn.Sequential(nn.Linear(in_planes, in_planes), nn.ReLU(inplace=True))
        else:
            self.linear1 = nn.Sequential(
                nn.Linear(out_planes, out_planes), nn.BatchNorm1d(out_planes), nn.ReLU(inplace=True)
            )
            self.linear2 = nn.Sequential(
                nn.Linear(in_planes, out_planes), nn.BatchNorm1d(out_planes), nn.ReLU(inplace=True)
            )
 
    def forward(self, pxo1, pxo2=None):
        if pxo2 is None:
            _, x, o = pxo1
            x_tmp = []
            for i in range(o.shape[0]):
                if i == 0:
                    s_i, e_i, cnt = 0, o[0], o[0]
                else:
                    s_i, e_i, cnt = o[i - 1], o[i], o[i] - o[i - 1]
                x_b = x[s_i:e_i, :]
                x_b = torch.cat((x_b, self.linear2(x_b.sum(0, True) / cnt).repeat(cnt, 1)), 1)
                x_tmp.append(x_b)
            x = self.linear1(torch.cat(x_tmp, 0))
        else:
            p1, x1, o1 = pxo1
            p2, x2, o2 = pxo2
            x = self.linear1(x1) + pointops.interpolation(p2, p1, self.linear2(x2), o2, o1)
        return x
 
 
# ------------------------------------------------------------------- blocks --
 
class Bottleneck(nn.Module):
    expansion = 1
 
    def __init__(self, in_planes, planes, share_planes=8, nsample=16,
                 temporal=False, temporal_nsample=8):
        super().__init__()
        self.linear1 = nn.Linear(in_planes, planes, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.transformer = ExtendedPointTransformerLayer(
            planes, planes, share_planes, nsample, temporal, temporal_nsample
        )
        self.bn2 = nn.BatchNorm1d(planes)
        self.linear3 = nn.Linear(planes, planes * self.expansion, bias=False)
        self.bn3 = nn.BatchNorm1d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, pxo, memory=None):
        p, x, o = pxo
        identity = x
        x = self.relu(self.bn1(self.linear1(x)))
        x = self.relu(self.bn2(self.transformer([p, x, o], memory)))
        x = self.bn3(self.linear3(x))
        x = self.relu(x + identity)
        return [p, x, o]
 
 
class EncStage(nn.Module):
    def __init__(self, down, blocks):
        super().__init__()
        self.down, self.blocks = down, nn.ModuleList(blocks)
 
    def forward(self, pxo, memory=None):
        pxo = self.down(pxo)
        for block in self.blocks:
            pxo = block(pxo, memory)
        return pxo
 
 
class DecStage(nn.Module):
    def __init__(self, up, blocks):
        super().__init__()
        self.up, self.blocks = up, nn.ModuleList(blocks)
 
    def forward(self, pxo1, pxo2=None, memory=None):
        p, _, o = pxo1
        pxo = [p, self.up(pxo1, pxo2), o]
        for block in self.blocks:
            pxo = block(pxo, memory)
        return pxo[1]
 
 
def _merge_memory(parts):
    """Concatenate several frames' memory for one scale, sample by sample."""
    n = parts[0]["offset"].numel()
    cat = {k: [] for k in ("coord", "feat", "dt")}
    off, count = [], 0
    for b in range(n):
        for m in parts:
            s = 0 if b == 0 else int(m["offset"][b - 1])
            e = int(m["offset"][b])
            for k in cat:
                cat[k].append(m[k][s:e])
            count += e - s
        off.append(count)
    out = {k: torch.cat(v) for k, v in cat.items()}
    out["offset"] = torch.tensor(off, dtype=torch.int32, device=out["coord"].device)
    return out
 
 
# ----------------------------------------------------------------- backbone --
 
class PointTransformerDet(nn.Module):
    def __init__(self, block, blocks, in_channels=4, num_classes=64,
                 temporal_stages=(2, 3, 4, 5), temporal_nsample=8,
                 memory_frames=2, frame_dt=0.5, fuse_scales=True):
        super().__init__()
        self.in_channels = in_channels
        planes = [32, 64, 128, 256, 512]
        share_planes = 8
        stride, nsample = [1, 4, 4, 4, 4], [8, 16, 16, 16, 16]
        self.temporal_stages = tuple(temporal_stages)
        self.frame_dt = frame_dt
        self.fuse_scales = fuse_scales
        self.use_memory = True
        self._frames = deque(maxlen=memory_frames)
        self._pose = None
 
        def make_block(dim, i):
            return block(dim, dim, share_planes, nsample[i],
                         temporal=(i + 1) in self.temporal_stages,
                         temporal_nsample=temporal_nsample)
 
        in_p = in_channels
        enc = []
        for i in range(5):
            down = TransitionDown(in_p, planes[i] * block.expansion, stride[i], nsample[i])
            in_p = planes[i] * block.expansion
            enc.append(EncStage(down, [make_block(in_p, i) for _ in range(blocks[i])]))
        self.enc1, self.enc2, self.enc3, self.enc4, self.enc5 = enc
 
        dec = []
        for i in reversed(range(5)):
            up = TransitionUp(in_p, None if i == 4 else planes[i] * block.expansion)
            in_p = planes[i] * block.expansion
            dec.append(DecStage(up, [make_block(in_p, i)]))
        self.dec5, self.dec4, self.dec3, self.dec2, self.dec1 = dec
 
        if fuse_scales:
            self.fuse_proj = nn.ModuleList([
                nn.Sequential(nn.Linear(planes[i], planes[0]), nn.BatchNorm1d(planes[0]), nn.ReLU(inplace=True))
                for i in range(1, 5)
            ])
            self.fuse = nn.Sequential(
                nn.Linear(5 * planes[0], planes[0]), nn.BatchNorm1d(planes[0]), nn.ReLU(inplace=True)
            )
        self.cls = nn.Sequential(
            nn.Linear(planes[0], planes[0]),
            nn.BatchNorm1d(planes[0]),
            nn.ReLU(inplace=True),
            nn.Linear(planes[0], num_classes),
        )
 
    # ---- memory management ----
    def reset_memory(self):
        self._frames.clear()
        self._pose = None
 
    def set_ego_pose(self, lidar_to_global):
        """4x4 lidar->global transform of the frame about to be processed (optional)."""
        self._pose = torch.as_tensor(lidar_to_global, dtype=torch.float32)
 
    def _build_memory(self, pose, device, batch_size):
        if not self.use_memory or not self._frames:
            return None
        if self._frames[-1]["batch"] != batch_size:
            self.reset_memory()
            return None
        memory = {}
        for s in self.temporal_stages:
            parts = []
            for back, frame in enumerate(reversed(self._frames), start=1):
                m = frame["stages"][s]
                coord = m["coord"]
                if pose is not None and frame["pose"] is not None:
                    T = torch.linalg.inv(pose.to(device)) @ frame["pose"].to(device)
                    coord = coord @ T[:3, :3].T + T[:3, 3]
                parts.append(dict(
                    coord=coord, feat=m["feat"], offset=m["offset"],
                    dt=torch.full((coord.shape[0], 1), back * self.frame_dt, device=device),
                ))
            memory[s] = parts[0] if len(parts) == 1 else _merge_memory(parts)
        return memory
 
    def _push_memory(self, pyramid, pose, batch_size):
        self._frames.append(dict(
            batch=batch_size, pose=pose,
            stages={s: dict(coord=pyramid[s][0].detach(), feat=pyramid[s][1].detach(),
                            offset=pyramid[s][2].detach().int()) for s in self.temporal_stages},
        ))
 
    # ---- forward ----
    def forward(self, data_dict):
        p0, x0, o0 = data_dict["coord"], data_dict["feat"], data_dict["offset"].int()
        if data_dict.get("reset_memory"):
            self.reset_memory()
        pose = data_dict.get("ego_pose", self._pose)
        if pose is not None:
            pose = torch.as_tensor(pose, dtype=torch.float32)
        memory = data_dict.get("memory")
        if memory is None:
            memory = self._build_memory(pose, p0.device, o0.numel())
        mem = lambda s: None if memory is None else memory.get(s)
 
        p1, x1, o1 = self.enc1([p0, x0, o0], mem(1))
        p2, x2, o2 = self.enc2([p1, x1, o1], mem(2))
        p3, x3, o3 = self.enc3([p2, x2, o2], mem(3))
        p4, x4, o4 = self.enc4([p3, x3, o3], mem(4))
        p5, x5, o5 = self.enc5([p4, x4, o4], mem(5))
 
        x5 = self.dec5([p5, x5, o5], None, mem(5))
        x4 = self.dec4([p4, x4, o4], [p5, x5, o5], mem(4))
        x3 = self.dec3([p3, x3, o3], [p4, x4, o4], mem(3))
        x2 = self.dec2([p2, x2, o2], [p3, x3, o3], mem(2))
        x1 = self.dec1([p1, x1, o1], [p2, x2, o2], mem(1))
 
        if self.use_memory:
            pyramid = {1: (p1, x1, o1), 2: (p2, x2, o2), 3: (p3, x3, o3),
                       4: (p4, x4, o4), 5: (p5, x5, o5)}
            self._push_memory(pyramid, pose, o0.numel())
 
        if self.fuse_scales:
            up = [x1]
            for proj, (pk, xk, ok) in zip(self.fuse_proj, [(p2, x2, o2), (p3, x3, o3), (p4, x4, o4), (p5, x5, o5)]):
                up.append(pointops.interpolation(pk, p1, proj(xk), ok, o1))
            x1 = self.fuse(torch.cat(up, dim=1))
        return self.cls(x1)
 
 
@MODELS.register_module("PointTransformer-Det26")
class PointTransformerDet26(PointTransformerDet):
    def __init__(self, **kwargs):
        super().__init__(Bottleneck, [1, 1, 1, 1, 1], **kwargs)
 
 
@MODELS.register_module("PointTransformer-Det38")
class PointTransformerDet38(PointTransformerDet):
    def __init__(self, **kwargs):
        super().__init__(Bottleneck, [1, 2, 2, 2, 2], **kwargs)
 
 
@MODELS.register_module("PointTransformer-Det50")
class PointTransformerDet50(PointTransformerDet):
    def __init__(self, **kwargs):
        super().__init__(Bottleneck, [1, 2, 3, 5, 2], **kwargs)