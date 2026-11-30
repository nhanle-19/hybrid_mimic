"""Motion command variants for the flat BeyondMimic baseline."""

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand


class FlatMotionCommand(MotionCommand):
    """Enable balanced multi-clip sampling for flat policy training."""

    supports_motion_library = True
