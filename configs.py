config_org = dict(
    data=dict(
        version="v1.0-mini",
        dataroot="./datasets/nuscences-mini",
        train_split="mini_train",
        val_split="mini_val",
        # x_min, y_min, z_min, x_max, y_max, z_max in the lidar frame (meters)
        point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0],
        grid_size=0.2,  # voxel size (meters) used to thin the point cloud
        max_points=40000,  # random subsample if there are still more points than this
        min_lidar_points=5,  # ignore ground-truth boxes with fewer lidar points
    ),
    model=dict(
        # Any Pointcept backbone that maps (coord, feat, offset) -> per-point features.
        backbone_type="PointTransformer-Seg26",
        in_channels=4,  # must match the feature size produced by the dataset (x, y, z, intensity)
        feature_dim=64,  # size of the per-point feature the backbone outputs
        head_hidden_dim=128,
    ),
    loss=dict(
        background_weight=0.3,  # background points vastly outnumber object points
        box_loss_weight=1.0,
    ),
    decode=dict(
        score_threshold=0.4,  # per-point "is an object" probability
        cluster_radius=1.0,  # meters, voted centers closer than this merge into one detection
        min_cluster_points=5,  # clusters with fewer points are discarded
        max_detections=100,
    ),
    tracking=dict(
        max_match_distance=3.0,  # meters, between a predicted track and a detection
        max_age=2,  # frames a track survives without a matching detection
        min_hits=2,  # detections needed before a track is reported
        velocity_momentum=0.5,  # 0 = trust the newest velocity, 1 = never update
    ),
    evaluation=dict(
        match_distance=2.0,  # meters, between a ground-truth box and a reported track
    ),
    train=dict(
        batch_size=16,
        num_workers=4,
        epochs=50,
        learning_rate=1e-3,
        weight_decay=1e-2,
    ),
)


config_mod = dict(
    data=dict(
        version="v1.0-mini",
        dataroot="./datasets/nuscences-mini",
        train_split="mini_train",
        val_split="mini_val",
        point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0],
        grid_size=0.2,
        max_points=40000,
        min_lidar_points=5,
        return_prev_frame=True,   # NEW: dataset also returns the previous keyframe, its
                                  #      prev_to_cur transform, and per-point "instance" ids
    ),
    model=dict(
        backbone_type="PointTransformer-Det26",   # CHANGED: temporal backbone
        in_channels=4,
        feature_dim=64,
        head_hidden_dim=128,
        temporal_stages=[2, 3, 4, 5],  # NEW: scales with cross-attention (stage 1 is full-res, costly)
        embed_dim=64,                  # NEW: identity embedding size
    ),
    temporal=dict(                     # NEW
        frame_dt=0.5,          # seconds between nuScenes keyframes
        memory_frames=2,       # inference: previous frames kept in memory (merge_memories)
        memory_dropout=0.2,    # training: drop memory this often so the net also works without it
        point_dropout=0.1,     # training: randomly drop foreground points to simulate occlusion
    ),
    loss=dict(
        background_weight=0.3,
        box_loss_weight=1.0,
        embed_loss_weight=0.1,  # NEW
    ),
    decode=dict(
        score_threshold=0.4,
        cluster_radius=1.0,
        min_cluster_points=5,
        max_detections=100,
    ),
    tracking=dict(
        max_match_distance=3.0,
        max_age=5,                # CHANGED (was 2): survive about 2.5 s of occlusion
        min_hits=2,
        velocity_momentum=0.5,
        appearance_weight=0.5,    # NEW: weight of embedding cosine distance in the cost
        gate_growth=0.5,          # NEW: gate widens by this fraction per missed frame
        embedding_momentum=0.9,   # NEW: EMA for each track's embedding
    ),
    evaluation=dict(match_distance=2.0),
    train=dict(
        batch_size=8,             # CHANGED (was 16): two forward passes per step (prev + current)
        num_workers=4,
        epochs=50,
        learning_rate=1e-3,
        weight_decay=1e-2,
    ),
)