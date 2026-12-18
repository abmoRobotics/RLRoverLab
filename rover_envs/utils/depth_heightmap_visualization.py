"""Read-only views of the projected policy grid; Kit imports are lazy."""

from __future__ import annotations

from types import SimpleNamespace
import weakref

import numpy as np

from rover_envs.utils.depth_heightmap import GRID_SIDE


class ProjectedHeightmapObservationView:
    """Display one bounded RGBA image rather than 10,201 time-series plots."""

    def __init__(self, manager, projection_provider):
        self._manager, self._projection_provider = manager, projection_provider

    def __getattr__(self, name):
        return getattr(self._manager, name)

    def get_active_iterable_terms(self, env_idx: int):
        terms = []
        for name, value in self._manager.get_active_iterable_terms(env_idx=env_idx):
            if name == "policy-height_scan":
                heights = np.asarray(value, dtype=np.float32).reshape(GRID_SIDE, GRID_SIDE)
                # Fixed -1..+1 m display range; raised rocks are negative heights.
                gray = np.rint((np.clip(heights, -1, 1) + 1) * 127.5).astype(np.uint8)
                rgba = np.empty((GRID_SIDE, GRID_SIDE, 4), dtype=np.uint8)
                rgba[..., :3], rgba[..., 3] = gray[..., None], 255
                projection = self._projection_provider()
                if projection is not None and projection.valid is not None:
                    valid = projection.valid[env_idx].detach().cpu().numpy().reshape(GRID_SIDE, GRID_SIDE)
                    rgba[~valid, :3] = (45, 60, 80)
                terms.append(("Projected heightmap (signed metres; unknown blue)", rgba))
            else:
                terms.append((name, value))
        return terms


class ViewportHeightmapPoints:
    """Draw world-space dots in the viewport UI, outside sensor render products."""

    def __init__(self, *, viewport_window=None, scene_module=None):
        if viewport_window is None:
            from omni.kit.viewport.utility import get_active_viewport_window
            viewport_window = get_active_viewport_window()
        if viewport_window is None:
            raise RuntimeError("Projected Heightmap dots require an open Kit viewport.")
        if scene_module is None:
            from omni.ui import scene as scene_module

        self._viewport_api = viewport_window.viewport_api
        self._frame = viewport_window.get_frame("RLRoverLabProjectedHeightmap")
        with self._frame:
            self._scene_view = scene_module.SceneView(visible=False)
            with self._scene_view.scene:
                self._points = scene_module.Points(
                    [[0., 0., 0.]], colors=[(1., .15, .15, 1.)], sizes=[4.],
                )
        # The viewport maintains the overlay's camera matrices as the user navigates.
        self._viewport_api.add_scene_view(self._scene_view)

    def set_visibility(self, visible):
        self._scene_view.visible = bool(visible)

    def visualize(self, *, translations):
        positions = translations.detach().cpu().tolist()
        self._points.positions = positions
        self._points.colors = [(1., .15, .15, 1.)] * len(positions)
        self._points.sizes = [4.] * len(positions)

    def close(self):
        if self._scene_view is not None:
            self._scene_view.visible = False
            self._viewport_api.remove_scene_view(self._scene_view)
            self._scene_view.scene.clear()
            self._frame.clear()
            self._scene_view = self._points = self._frame = None
            self._viewport_api = None


class ProjectedHeightmapVisualizer:
    """The scanner-style checkbox visualizes cached, valid grid-cell centres."""

    has_debug_vis_implementation = True

    def __init__(self, projection_provider, *, marker_factory=None, subscribe=None):
        self.cfg = SimpleNamespace(debug_vis=False)
        self._provider = projection_provider
        self._marker_factory = marker_factory or self._make_markers
        self._subscribe = subscribe or self._subscribe_to_updates
        self._markers = self._handle = None
        self._last_revision = None
        self.enabled = False

    @staticmethod
    def _make_markers():
        from isaaclab.markers import VisualizationMarkers
        from isaaclab.markers.config import RAY_CASTER_MARKER_CFG
        # Standard markers have no physics and exclude depth/secondary rays.
        return VisualizationMarkers(RAY_CASTER_MARKER_CFG.replace(prim_path="/Visuals/ProjectedHeightmap"))

    def _subscribe_to_updates(self):
        import omni.kit.app
        return omni.kit.app.get_app_interface().get_post_update_event_stream().create_subscription_to_pop(
            lambda event, obj=weakref.proxy(self): obj.update(),
        )

    def set_debug_vis(self, enabled: bool):
        self.enabled = self.cfg.debug_vis = bool(enabled)
        if not self.enabled:
            if self._handle is not None:
                self._handle.unsubscribe()
                self._handle = None
            if self._markers is not None:
                self._markers.set_visibility(False)
            return
        if self._markers is None:
            self._markers = self._marker_factory()
        if self._handle is None:
            self._handle = self._subscribe()
        self._last_revision = None
        self.update()

    def update(self):
        if not self.enabled:
            return
        projection = self._provider()
        if projection is None:
            self._markers.set_visibility(False)
            return
        if projection.revision == self._last_revision:
            return
        self._last_revision = projection.revision
        points = projection.world_points()
        visible = points is not None and len(points) > 0
        self._markers.set_visibility(visible)
        if visible:
            self._markers.visualize(translations=points)

    def close(self):
        self.set_debug_vis(False)
        close = getattr(self._markers, "close", None)
        if close is not None:
            close()
        self._markers = None


def attach_projected_heightmap_toggle(env, *, viewport_only=False):
    """Append the standard checkbox to the existing Isaac Lab debug panel."""
    window = getattr(env, "_window", None)
    if window is None or "debug_vstack" not in window.ui_window_elements:
        return None
    visualizer = ProjectedHeightmapVisualizer(
        lambda: getattr(env, "_depth_heightmap_projection", None),
        marker_factory=ViewportHeightmapPoints if viewport_only else None,
    )
    with window.ui_window_elements["debug_vstack"]:
        window._create_debug_vis_ui_element("Projected Heightmap", visualizer)
    return visualizer
