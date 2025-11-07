from src.render.farm_manager import (
    NodeStatus,
    RenderEngine,
    RenderFarmMaster,
    RenderNode,
    RenderPriority,
)

if __name__ == "__main__":
    # Initialize render farm
    farm = RenderFarmMaster()

    # Register nodes
    node = RenderNode(
        node_id="node-001",
        hostname="render-node-1",
        ip_address="192.168.1.100",
        port=8000,
        status=NodeStatus.IDLE,
        cpu_cores=16,
        memory_gb=32.0,
        gpu_info={"model": "RTX 3090", "memory": 24},
        supported_engines=[RenderEngine.FFMPEG, RenderEngine.BLENDER],
    )

    farm.register_node(node)

    # Submit job
    job_id = farm.submit_job(
        "/path/to/input.mp4",
        "/path/to/output.mp4",
        {
            "video_codec": "libx264",
            "quality": 23,
            "resolution": "1920x1080",
            "audio_codec": "aac",
            "audio_bitrate": 192,
        },
        engine=RenderEngine.FFMPEG,
        priority=RenderPriority.HIGH,
    )

    print(f"✅ Job submitted: {job_id}")

    # Get statistics
    stats = farm.get_statistics()
    print(f"📊 Farm statistics: Queue={stats.queue_length}, Nodes={len(farm.scheduler.nodes)}")
