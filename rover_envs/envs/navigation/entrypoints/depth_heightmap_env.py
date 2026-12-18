"""Depth-derived heightmap tasks with simulator pose and cached debug views."""

from .rover_env import RoverEnv
from .cd_frame_env import ResetPrimedCDFrameEnv
from rover_envs.utils.depth_heightmap_visualization import (
    ProjectedHeightmapObservationView, attach_projected_heightmap_toggle,
)


class DepthHeightmapSimOriEnv(RoverEnv):
    def __init__(self, cfg, **kwargs):
        self._projected_heightmap_visualizer = None
        super().__init__(cfg, **kwargs)
        self._projected_heightmap_visualizer = attach_projected_heightmap_toggle(self)

    def setup_manager_visualizers(self):
        super().setup_manager_visualizers()
        visualizer = self.manager_visualizers.get("observation_manager")
        if visualizer is not None and not isinstance(visualizer._manager, ProjectedHeightmapObservationView):
            visualizer._manager = ProjectedHeightmapObservationView(
                self.observation_manager, lambda: getattr(self, "_depth_heightmap_projection", None),
            )

    def close(self):
        visualizer = getattr(self, "_projected_heightmap_visualizer", None)
        if visualizer is not None:
            visualizer.close()
            self._projected_heightmap_visualizer = None
        super().close()


class StereoDepthHeightmapSimOriEnv(ResetPrimedCDFrameEnv):
    """Reset-safe CD stepping and cached height-map views that cannot enter RGB inputs."""

    def __init__(self, cfg, **kwargs):
        self._projected_heightmap_visualizer = None
        super().__init__(cfg, **kwargs)
        self._projected_heightmap_visualizer = attach_projected_heightmap_toggle(self, viewport_only=True)

    def setup_manager_visualizers(self):
        super().setup_manager_visualizers()
        visualizer = self.manager_visualizers.get("observation_manager")
        if visualizer is not None and not isinstance(visualizer._manager, ProjectedHeightmapObservationView):
            visualizer._manager = ProjectedHeightmapObservationView(
                self.observation_manager, lambda: getattr(self, "_depth_heightmap_projection", None),
            )

    def close(self):
        visualizer = getattr(self, "_projected_heightmap_visualizer", None)
        if visualizer is not None:
            visualizer.close()
            self._projected_heightmap_visualizer = None
        super().close()
